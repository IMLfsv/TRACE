from __future__ import annotations
import torch
from torch import nn
import logging
import math
import operator
from typing import Dict, Iterable

logger = logging.getLogger(__name__)


class StrictRankTBR(nn.Module):
    """Reveal-time label statistics and grouped Rank-TBR solving."""

    def __init__(self, feature_dim: int, num_classes: int, lambda_reg: float = 0.001):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.lambda_reg = float(lambda_reg)
        if self.feature_dim <= 0 or self.num_classes <= 0:
            raise ValueError("feature_dim and num_classes must be positive.")
        if not math.isfinite(self.lambda_reg) or self.lambda_reg <= 0:
            raise ValueError("lambda_reg must be finite and positive.")
        self.register_buffer("R", torch.eye(self.feature_dim) * (1.0 / self.lambda_reg))
        self.register_buffer("W", torch.zeros(self.feature_dim, self.num_classes))
        self.register_buffer("G", torch.zeros(self.feature_dim, self.feature_dim))
        self.register_buffer("Q", torch.zeros(self.feature_dim, self.num_classes))
        self.register_buffer("feature_sum", torch.zeros(self.feature_dim))
        self.register_buffer("class_counts", torch.zeros(self.num_classes))
        self.num_samples = 0
        self.last_pi = None
        self.initialized = False
        logger.info(
            "Analytic classifier initialized | feature_dim=%d | num_classes=%d | lambda=%.6f",
            self.feature_dim,
            self.num_classes,
            self.lambda_reg,
        )
        self.register_buffer("bias", torch.zeros(self.num_classes))
        self.register_buffer("teacher_slope", torch.ones(self.num_classes))
        self.register_buffer("teacher_intercept", torch.zeros(self.num_classes))
        self.register_buffer("tbr_teacher_W", torch.zeros(self.feature_dim, self.num_classes))
        self.last_tbr_report: Dict[str, float] = {}
        self.register_buffer("label_G", torch.zeros(num_classes, feature_dim, feature_dim))
        self.register_buffer("label_Q", torch.zeros(feature_dim, num_classes))
        self.register_buffer("label_feature_sum", torch.zeros(num_classes, feature_dim))
        self.register_buffer("label_sample_counts", torch.zeros(num_classes))
        self.register_buffer("revealed_mask", torch.zeros(num_classes, dtype=torch.bool))
        self.last_strictmask_report: dict[str, float] = {}
        self.register_buffer(
            "label_birth_group", torch.full((self.num_classes,), -1, dtype=torch.long)
        )
        self._next_birth_group = 0

    @torch.no_grad()
    def _sanitize_(self) -> None:
        self.R.copy_(torch.nan_to_num(self.R, nan=0.0, posinf=0.0, neginf=0.0))
        self.W.copy_(torch.nan_to_num(self.W, nan=0.0, posinf=0.0, neginf=0.0))
        self.bias.copy_(torch.nan_to_num(self.bias, nan=0.0, posinf=0.0, neginf=0.0))
        col_norm = torch.linalg.norm(self.W, dim=0, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(25.0 / col_norm, max=1.0)
        self.W.mul_(scale)
        self.bias.mul_(scale.squeeze(0))
        self.teacher_slope.copy_(
            torch.nan_to_num(self.teacher_slope, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-06)
        )
        self.teacher_intercept.copy_(
            torch.nan_to_num(self.teacher_intercept, nan=0.0, posinf=0.0, neginf=0.0)
        )
        self.tbr_teacher_W.copy_(
            torch.nan_to_num(self.tbr_teacher_W, nan=0.0, posinf=0.0, neginf=0.0)
        )

    @torch.no_grad()
    def _update_revealed_statistics(
        self, Z: torch.Tensor, Y_observed: torch.Tensor, observed_class_ids: Iterable[int]
    ) -> None:
        """Update only labels revealed at the current session.

        ``Y_observed`` has exactly one column per ``observed_class_ids``.  The
        full multi-hot annotation is deliberately never passed to this method.
        """
        class_ids = [int(idx) for idx in observed_class_ids]
        if Z.numel() == 0 or not class_ids:
            return
        if Y_observed.ndim != 2 or Y_observed.shape[1] != len(class_ids):
            raise ValueError(
                "Strict-mask update requires a target matrix whose columns exactly match observed_class_ids."
            )
        if min(class_ids) < 0 or max(class_ids) >= self.num_classes:
            raise IndexError("observed_class_ids contains an out-of-range class index")
        device = self.W.device
        dtype = self.W.dtype
        z = torch.nan_to_num(Z.detach(), nan=0.0, posinf=0.0, neginf=0.0).to(
            device=device, dtype=dtype
        )
        y = torch.nan_to_num(Y_observed.detach(), nan=0.0, posinf=0.0, neginf=0.0).to(
            device=device, dtype=dtype
        )
        ids = torch.as_tensor(class_ids, device=device, dtype=torch.long)
        batch_gram = z.t() @ z
        batch_sum = z.sum(dim=0)
        self.label_G.index_add_(0, ids, batch_gram.unsqueeze(0).expand(len(class_ids), -1, -1))
        self.label_Q[:, ids] += z.t() @ y
        self.label_feature_sum.index_add_(0, ids, batch_sum.unsqueeze(0).expand(len(class_ids), -1))
        self.label_sample_counts[ids] += float(z.shape[0])
        self.class_counts[ids] += y.sum(dim=0)
        self.revealed_mask[ids] = True
        self.Q.copy_(self.label_Q)
        self.feature_sum.copy_(self.label_feature_sum.sum(dim=0))
        self.num_samples = int(self.label_sample_counts.max().item())

    @torch.no_grad()
    def update_statistics(self, Z, Y_observed, observed_class_ids):
        class_ids = [operator.index(index) for index in observed_class_ids]
        if len(set(class_ids)) != len(class_ids):
            raise ValueError("observed_class_ids must be unique.")
        if class_ids and (min(class_ids) < 0 or max(class_ids) >= self.num_classes):
            raise IndexError("observed_class_ids contains an out-of-range class index.")
        if Z.ndim != 2 or Z.shape[1] != self.feature_dim:
            raise ValueError("Features must have shape [batch, feature_dim].")
        if Y_observed.ndim != 2 or Y_observed.shape != (Z.shape[0], len(class_ids)):
            raise ValueError("Targets must have shape [batch, number of observed classes].")
        if Z.shape[0] == 0 or not class_ids:
            return
        # Recover the counter from saved buffers when resuming a checkpoint.
        self._next_birth_group = int(self.label_birth_group.max().item()) + 1
        if class_ids:
            ids = torch.as_tensor(class_ids, device=self.revealed_mask.device, dtype=torch.long)
            new_ids = ids[~self.revealed_mask.index_select(0, ids)]
            if new_ids.numel():
                self.label_birth_group[new_ids] = int(self._next_birth_group)
                self._next_birth_group += 1
        return self._update_revealed_statistics(Z, Y_observed, class_ids)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Accept group assignments saved before the field was renamed.
        old_key, new_key = prefix + "search_label_birth_group", prefix + "label_birth_group"
        if old_key in state_dict:
            state_dict.setdefault(new_key, state_dict.pop(old_key))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def _label_balanced_q(
        self, class_idx: int, gamma: float, clip_value: float, eps: float = 1e-06
    ) -> torch.Tensor:
        n = float(self.label_sample_counts[class_idx].item())
        q = self.label_Q[:, class_idx]
        if n <= 0.0:
            return torch.zeros_like(q)
        count = self.class_counts[class_idx]
        pi = (count / n).clamp(min=eps, max=1.0 - eps)
        pos_value = ((1.0 - pi) / pi).pow(gamma / 2.0)
        neg_value = (pi / (1.0 - pi)).pow(gamma / 2.0)
        feature_sum = self.label_feature_sum[class_idx]
        balanced = q * pos_value - (feature_sum - q) * neg_value
        if clip_value is not None:
            scale = feature_sum.abs().mean().clamp_min(1e-06)
            balanced = balanced.clamp(min=-float(clip_value) * scale, max=float(clip_value) * scale)
        return balanced

    @torch.no_grad()
    def solve_from_statistics(self, use_tbr=True, tbr_gamma=0.5, tbr_clip=5.0):
        device, dtype = (self.W.device, self.W.dtype)
        ids = (
            torch.nonzero(self.revealed_mask & (self.label_sample_counts > 0), as_tuple=False)
            .flatten()
            .tolist()
        )
        eye64 = torch.eye(self.feature_dim, dtype=torch.float64)
        raw_w = torch.zeros(self.feature_dim, self.num_classes, dtype=torch.float64)
        teacher_w = torch.zeros_like(raw_w)
        bias = torch.zeros(self.num_classes, dtype=torch.float64)
        slope = torch.ones(self.num_classes, dtype=torch.float64)
        intercept = torch.zeros(self.num_classes, dtype=torch.float64)
        fallback = torch.zeros(self.num_classes, dtype=torch.bool)
        pi_all = torch.zeros(self.num_classes, dtype=torch.float64)
        report_rows = []
        groups = {}
        for class_idx in ids:
            group = int(self.label_birth_group[class_idx].item())
            groups.setdefault(group if group >= 0 else class_idx, []).append(class_idx)
        for group_ids in groups.values():
            reference = group_ids[0]
            g = self.label_G[reference].detach().to("cpu", dtype=torch.float64)
            fsum = self.label_feature_sum[reference].detach().to("cpu", dtype=torch.float64)
            n = float(self.label_sample_counts[reference].item())
            columns = torch.as_tensor(group_ids, device=self.label_Q.device, dtype=torch.long)
            q_raw = self.label_Q.index_select(1, columns).detach().to("cpu", dtype=torch.float64)
            gram = g + self.lambda_reg * eye64
            chol, info = torch.linalg.cholesky_ex(gram)
            if bool((info != 0).any().item()):
                raw_group = torch.linalg.solve(gram, q_raw)
            else:
                raw_group = torch.cholesky_solve(q_raw, chol)
            teacher_group = raw_group
            if use_tbr:
                q_teacher = torch.stack(
                    [
                        self._label_balanced_q(class_idx, tbr_gamma, tbr_clip)
                        .detach()
                        .to("cpu", dtype=torch.float64)
                        for class_idx in group_ids
                    ],
                    dim=1,
                )
                if bool((info != 0).any().item()):
                    teacher_group = torch.linalg.solve(gram, q_teacher)
                else:
                    teacher_group = torch.cholesky_solve(q_teacher, chol)
            for local, class_idx in enumerate(group_ids):
                raw = raw_group[:, local]
                teacher = teacher_group[:, local]
                positive_count = float(self.class_counts[class_idx].item())
                pi = min(max(positive_count / max(n, 1.0), 1e-06), 1.0 - 1e-06)
                pi_all[class_idx] = pi
                class_bias = torch.tensor(0.0, dtype=torch.float64)
                class_slope = torch.tensor(1.0, dtype=torch.float64)
                class_intercept = torch.tensor(0.0, dtype=torch.float64)
                class_fallback = False
                if use_tbr:
                    raw_mean = fsum @ raw / n
                    teacher_mean = fsum @ teacher / n
                    raw_second = (raw * (g @ raw)).sum() / n
                    cross_second = (raw * (g @ teacher)).sum() / n
                    raw_var = (raw_second - raw_mean.square()).clamp_min(1e-12)
                    unconstrained = (cross_second - raw_mean * teacher_mean) / raw_var
                    class_fallback = (
                        not bool(torch.isfinite(unconstrained))
                        or float(unconstrained.item()) <= 1e-06
                    )
                    class_slope = (
                        torch.tensor(1.0, dtype=torch.float64)
                        if class_fallback
                        else unconstrained.clamp(0.001, 100.0)
                    )
                    class_intercept = teacher_mean - class_slope * raw_mean
                    class_bias = (class_intercept / class_slope).clamp(-30.0, 30.0)
                raw_w[:, class_idx] = raw
                teacher_w[:, class_idx] = teacher
                bias[class_idx] = class_bias
                slope[class_idx] = class_slope
                intercept[class_idx] = class_intercept
                fallback[class_idx] = class_fallback
                report_rows.append(
                    (n, pi, abs(float(class_bias.item())), float(class_slope.item()))
                )
        self.W.copy_(raw_w.to(device=device, dtype=dtype))
        self.bias.copy_(bias.to(device=device, dtype=dtype))
        self.teacher_slope.copy_(slope.to(device=device, dtype=dtype))
        self.teacher_intercept.copy_(intercept.to(device=device, dtype=dtype))
        self.tbr_teacher_W.copy_(teacher_w.to(device=device, dtype=dtype))
        self.R.copy_(torch.eye(self.feature_dim, device=device, dtype=dtype) / self.lambda_reg)
        self.last_pi = pi_all.to(device=device, dtype=dtype)
        self.initialized = bool(ids)
        self._sanitize_()
        if report_rows:
            values = torch.tensor(report_rows, dtype=torch.float64)
            self.last_tbr_report = {
                "num_samples": float(values[:, 0].mean().item()),
                "mean_pi": float(values[:, 1].mean().item()),
                "mean_abs_bias": float(values[:, 2].mean().item()),
                "mean_scale": float(values[:, 3].mean().item()),
                "mean_threshold": float((-self.bias[ids]).mean().item()),
                "num_flipped_classes": float(fallback[ids].sum().item()),
                "mean_teacher_intercept": float(intercept[ids].mean().item()),
            }
        else:
            self.last_tbr_report = {}
        self.last_strictmask_report = {
            "revealed_labels": float(len(ids)),
            "mean_label_samples": (
                float(self.label_sample_counts[ids].mean().item()) if ids else 0.0
            ),
            "future_stat_nonzero": float(
                (self.label_sample_counts[~self.revealed_mask] > 0).sum().item()
            ),
        }

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        weight = self.W.to(device=Z.device, dtype=Z.dtype)
        bias = self.bias.to(device=Z.device, dtype=Z.dtype)
        return Z @ weight + bias.unsqueeze(0)
