from __future__ import annotations
import torch
from torch import nn
from typing import Iterable
import operator


def prepare_targets(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Accept full multi-hot matrices or integer class IDs without ambiguity."""
    if y.ndim == 2 and y.shape[1] == num_classes:
        return y.float()
    if y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1):
        if not torch.isfinite(y).all() or not torch.equal(y, y.long().to(y.dtype)):
            raise ValueError("Class IDs must be finite integers.")
        ids = y.long().reshape(-1)
        if ids.numel() and (ids.min() < 0 or ids.max() >= num_classes):
            raise ValueError("Class ID is outside the configured class range.")
        return torch.nn.functional.one_hot(ids, num_classes=num_classes).float()
    raise ValueError("Targets must be [batch, num_classes] or integer class IDs.")


def _binary_f1_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    preds = logits > 0
    preds = preds.to(dtype=torch.float64)
    labels = labels.to(dtype=torch.float64)
    tp = (preds * labels).sum()
    fp = (preds * (1.0 - labels)).sum()
    fn = ((1.0 - preds) * labels).sum()
    denom = (2.0 * tp + fp + fn).clamp_min(1e-12)
    return 2.0 * tp / denom


def _macro_f1_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if logits.numel() == 0:
        return 0.0
    class_scores = []
    for class_idx in range(logits.shape[1]):
        class_scores.append(_binary_f1_from_logits(logits[:, class_idx], labels[:, class_idx]))
    return float(torch.stack(class_scores).mean().item())


class LOR(nn.Module):
    """Prevalence-aware operating-point calibration with revealed labels only."""

    def __init__(
        self,
        *,
        num_classes: int,
        delta_min_z: float = -1.5,
        delta_max_z: float = 1.5,
        delta_steps: int = 31,
        prevalence_eps: float = 1e-06,
        enable_delta_tuning: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.delta_min_z = float(delta_min_z)
        self.delta_max_z = float(delta_max_z)
        self.delta_steps = int(delta_steps)
        self.prevalence_eps = float(prevalence_eps)
        self.enable_delta_tuning = bool(enable_delta_tuning)
        self.register_buffer("thresholds", torch.zeros(self.num_classes, dtype=torch.float32))
        self.register_buffer(
            "threshold_fitted_mask", torch.zeros(self.num_classes, dtype=torch.bool)
        )
        self.register_buffer("z_star", torch.zeros(self.num_classes, dtype=torch.float32))
        self.register_buffer("last_neg_mean", torch.zeros(self.num_classes, dtype=torch.float32))
        self.register_buffer("last_neg_std", torch.ones(self.num_classes, dtype=torch.float32))
        self.register_buffer("last_pi", torch.zeros(self.num_classes, dtype=torch.float32))
        self.register_buffer("last_pos_counts", torch.zeros(self.num_classes, dtype=torch.float32))
        self.register_buffer("last_delta", torch.zeros(1, dtype=torch.float32))
        self.last_fit_report: dict[str, object] = {}
        self.last_class_rows: list[dict[str, object]] = []

    @torch.no_grad()
    def reset(self) -> None:
        self.thresholds.zero_()
        self.threshold_fitted_mask.zero_()
        self.z_star.zero_()
        self.last_neg_mean.zero_()
        self.last_neg_std.fill_(1.0)
        self.last_pi.zero_()
        self.last_pos_counts.zero_()
        self.last_delta.zero_()
        self.last_fit_report = {}
        self.last_class_rows = []

    def _select_delta(
        self,
        *,
        base_thresholds: torch.Tensor,
        sigma: torch.Tensor,
        seen_idx: torch.Tensor,
        raw_logits_seen: torch.Tensor,
        labels_seen: torch.Tensor,
    ) -> tuple[float, float]:
        if not self.enable_delta_tuning or raw_logits_seen.numel() == 0 or seen_idx.numel() == 0:
            shifted_logits = raw_logits_seen - base_thresholds[seen_idx].unsqueeze(0)
            return (0.0, _macro_f1_from_logits(shifted_logits, labels_seen))
        sigma_anchor = sigma[seen_idx].mean().clamp_min(1e-06)
        z_grid = torch.linspace(
            self.delta_min_z,
            self.delta_max_z,
            steps=max(2, self.delta_steps),
            device=raw_logits_seen.device,
            dtype=raw_logits_seen.dtype,
        )
        best_delta = 0.0
        best_f1 = -1.0
        zero_included = False
        for z_value in z_grid.tolist():
            delta = float(z_value) * float(sigma_anchor.item())
            shifted_logits = raw_logits_seen - (base_thresholds[seen_idx] + delta).unsqueeze(0)
            macro_f1 = _macro_f1_from_logits(shifted_logits, labels_seen)
            if abs(delta) < 1e-12:
                zero_included = True
            if macro_f1 > best_f1 + 1e-12:
                best_f1 = macro_f1
                best_delta = delta
        if not zero_included:
            shifted_logits = raw_logits_seen - base_thresholds[seen_idx].unsqueeze(0)
            macro_f1 = _macro_f1_from_logits(shifted_logits, labels_seen)
            if macro_f1 > best_f1 + 1e-12:
                best_f1 = macro_f1
                best_delta = 0.0
        return (best_delta, best_f1)

    def _build_group_summary(
        self, *, seen_idx: torch.Tensor, pos_counts: torch.Tensor, class_f1: torch.Tensor
    ) -> dict[str, float]:
        summary: dict[str, float] = {}
        if seen_idx.numel() == 0:
            return summary
        seen_counts = pos_counts[seen_idx]
        seen_f1 = class_f1[seen_idx]
        sorted_counts, order = torch.sort(seen_counts)
        sorted_f1 = seen_f1[order]
        num_seen = int(seen_idx.numel())
        half = max(1, num_seen // 2)
        summary["rare_half_f1"] = float(sorted_f1[:half].mean().item())
        summary["freq_half_f1"] = float(sorted_f1[-half:].mean().item())
        quartile_bins = 4
        for bucket_idx in range(quartile_bins):
            start = bucket_idx * num_seen // quartile_bins
            end = (bucket_idx + 1) * num_seen // quartile_bins
            if end <= start:
                end = min(num_seen, start + 1)
            summary[f"tier_{bucket_idx + 1}_f1"] = float(sorted_f1[start:end].mean().item())
            summary[f"tier_{bucket_idx + 1}_mean_pos"] = float(
                sorted_counts[start:end].mean().item()
            )
        return summary

    def apply_logits(self, logits: torch.Tensor) -> torch.Tensor:
        thresholds = self.thresholds.to(device=logits.device, dtype=logits.dtype)
        return logits - thresholds.unsqueeze(0)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        return self.apply_logits(logits) > 0

    def _compute_base_statistics(self, analytic_classifier):
        device, dtype = (analytic_classifier.W.device, analytic_classifier.W.dtype)
        if not hasattr(analytic_classifier, "label_G"):
            raise TypeError("LOR requires label-specific analytic statistics.")
        w = analytic_classifier.W.detach().to(device=device, dtype=dtype)
        bias = analytic_classifier.bias.detach().to(device=device, dtype=dtype)
        counts = analytic_classifier.class_counts.detach().to(device=device, dtype=dtype)
        ns = (
            analytic_classifier.label_sample_counts.detach()
            .to(device=device, dtype=dtype)
            .clamp_min(1.0)
        )
        sums = analytic_classifier.label_feature_sum.detach().to(device=device, dtype=dtype)
        grams = analytic_classifier.label_G.detach().to(device=device, dtype=dtype)
        raw_mu = (sums * w.t()).sum(dim=1) / ns
        second = torch.einsum("cd,cde,ce->c", w.t(), grams, w.t()) / ns
        sigma = torch.sqrt((second - raw_mu.square()).clamp_min(1e-12))
        pi = (counts / ns).clamp(min=self.prevalence_eps, max=1.0 - self.prevalence_eps)
        return (raw_mu + bias, sigma, pi, counts)

    @torch.no_grad()
    def fit_from_loader(
        self,
        *,
        analytic_classifier,
        calibration_loader,
        feature_extractor,
        score_fn,
        device,
        seen_class_ids: Iterable[int],
    ) -> bool:
        seen_idx = torch.as_tensor(
            sorted(set(operator.index(i) for i in seen_class_ids)), device=device, dtype=torch.long
        )
        if calibration_loader is None or seen_idx.numel() == 0:
            return False
        if seen_idx.min() < 0 or seen_idx.max() >= self.num_classes:
            raise ValueError("Seen class ID is outside the configured class range.")
        if not analytic_classifier.revealed_mask.index_select(
            0, seen_idx.to(analytic_classifier.revealed_mask.device)
        ).all():
            raise ValueError("LOR can only calibrate classes with revealed statistics.")
        features, labels_seen = ([], [])
        for x, y in calibration_loader:
            x = x.to(device)
            y = y.to(device)
            y = prepare_targets(y, self.num_classes)
            if y.shape[0] != x.shape[0]:
                raise ValueError("Feature and target batch sizes must match.")
            features.append(feature_extractor(x).detach())
            labels_seen.append(y.index_select(1, seen_idx).detach())
        if not features:
            return False
        cached_features = torch.cat(features, dim=0)
        cached_labels_seen = torch.cat(labels_seen, dim=0)
        raw_logits_seen = score_fn(cached_features).detach().index_select(1, seen_idx)
        mu_all, sigma, pi, pos_counts = self._compute_base_statistics(analytic_classifier)
        normal = torch.distributions.Normal(
            torch.tensor(0.0, device=device, dtype=mu_all.dtype),
            torch.tensor(1.0, device=device, dtype=mu_all.dtype),
        )
        z_star = normal.icdf(
            (1.0 - pi).clamp(min=self.prevalence_eps, max=1.0 - self.prevalence_eps)
        )
        base_thresholds = mu_all + z_star * sigma
        delta, best_macro_f1 = self._select_delta(
            base_thresholds=base_thresholds,
            sigma=sigma,
            seen_idx=seen_idx,
            raw_logits_seen=raw_logits_seen,
            labels_seen=cached_labels_seen,
        )
        final_seen = base_thresholds[seen_idx] + float(delta)
        shifted_seen = raw_logits_seen - final_seen.unsqueeze(0)
        class_f1 = torch.stack(
            [
                _binary_f1_from_logits(shifted_seen[:, local], cached_labels_seen[:, local])
                for local in range(seen_idx.numel())
            ]
        )
        class_f1_all = torch.zeros(self.num_classes, device=device, dtype=torch.float64)
        class_f1_all[seen_idx] = class_f1.to(dtype=class_f1_all.dtype)
        rows = []
        for local, class_idx in enumerate(seen_idx.tolist()):
            rows.append(
                {
                    "class_idx": class_idx,
                    "pos_count": float(pos_counts[class_idx].item()),
                    "pi": float(pi[class_idx].item()),
                    "z_star": float(z_star[class_idx].item()),
                    "neg_mean": float(mu_all[class_idx].item()),
                    "neg_std": float(sigma[class_idx].item()),
                    "threshold": float(final_seen[local].item()),
                    "class_f1": float(class_f1[local].item()),
                }
            )
        self.thresholds[seen_idx] = final_seen.to(
            device=self.thresholds.device, dtype=self.thresholds.dtype
        )
        self.z_star[seen_idx] = z_star[seen_idx].to(
            device=self.z_star.device, dtype=self.z_star.dtype
        )
        self.last_neg_mean[seen_idx] = mu_all[seen_idx].to(
            device=self.last_neg_mean.device, dtype=self.last_neg_mean.dtype
        )
        self.last_neg_std[seen_idx] = sigma[seen_idx].to(
            device=self.last_neg_std.device, dtype=self.last_neg_std.dtype
        )
        self.last_pi[seen_idx] = pi[seen_idx].to(
            device=self.last_pi.device, dtype=self.last_pi.dtype
        )
        self.last_pos_counts[seen_idx] = pos_counts[seen_idx].to(
            device=self.last_pos_counts.device, dtype=self.last_pos_counts.dtype
        )
        self.threshold_fitted_mask[seen_idx] = True
        self.last_delta.fill_(float(delta))
        self.last_fit_report = {
            "num_seen_classes": int(seen_idx.numel()),
            "delta": float(delta),
            "macro_f1": float(best_macro_f1),
            "mean_threshold": float(final_seen.mean().item()),
            "mean_neg_mean": float(mu_all[seen_idx].mean().item()),
            "mean_neg_std": float(sigma[seen_idx].mean().item()),
        }
        self.last_fit_report.update(
            self._build_group_summary(
                seen_idx=seen_idx, pos_counts=pos_counts, class_f1=class_f1_all
            )
        )
        self.last_class_rows = rows
        return True
