"""Frozen FMSE, reveal-time analytic learning, and LOR calibration."""

from __future__ import annotations
import operator

import torch
from torch import nn
import torch.nn.functional as F

from .backbone import HuBERTBackbone, ECGFMBackbone
from .features import (
    ECGPriorExtractorV2,
    FixedPriorProjection,
    FixedECGScatteringDescriptor,
    SignedDualRandomProjection,
    infer_prior_v2_schema,
    extract_prior_v2_batch,
    _fixed_projection,
)
from .classifier import StrictRankTBR
from .calibration import LOR, prepare_targets


class TRACE(nn.Module):
    """Core implementation. Inputs must already follow the chosen backbone's layout.

    ``backbone`` is a HuBERTBackbone or ECGFMBackbone wrapping a loaded model.
    Projection widths and algorithm parameters are explicit model parameters.
    """

    def __init__(
        self,
        backbone,
        *,
        num_classes: int,
        project_dim: int,
        prior_proj_dim: int,
        encoder_dim: int,
        wave_dim: int,
        alpha: float = 0.5,
        lambda_reg: float = 1e-3,
        use_tbr: bool = True,
        tbr_gamma: float = 0.5,
        tbr_clip: float = 5.0,
        use_lor: bool = True,
        delta_min_z: float = -1.5,
        delta_max_z: float = 1.5,
        delta_steps: int = 31,
        enable_delta_tuning: bool = True,
        prior_fs: int = 100,
        prior_signal_len: int = 1000,
        temperature: float = 0.05,
        use_bipolar_projection: bool = True,
    ):
        super().__init__()
        if not isinstance(backbone, (HuBERTBackbone, ECGFMBackbone)):
            raise TypeError("Use HuBERTBackbone or ECGFMBackbone around a loaded model.")
        if min(num_classes, project_dim, prior_proj_dim, encoder_dim, wave_dim) <= 0:
            raise ValueError("Class count and projection dimensions must be positive.")
        if lambda_reg <= 0:
            raise ValueError("lambda_reg must be positive.")
        self.ptm_adapter = backbone
        self.num_classes = int(num_classes)
        self.expansion_weight = float(alpha)
        self.temperature = float(temperature)
        self.use_tbr, self.tbr_gamma, self.tbr_clip = use_tbr, tbr_gamma, tbr_clip
        self.use_lor = bool(use_lor)
        self.joint_dim = project_dim + prior_proj_dim + encoder_dim + wave_dim
        self.ranpac_projection = SignedDualRandomProjection(
            backbone.hidden_size,
            project_dim,
            morph_beta=0.0,
            use_bipolar_projection=use_bipolar_projection,
        )
        self.prior_extractor = ECGPriorExtractorV2(fs=prior_fs)
        self.raw_prior_dim, self.prior_names = infer_prior_v2_schema(
            fs=prior_fs,
            lead_names=self.prior_extractor.lead_names,
            signal_len=prior_signal_len,
        )
        self.prior_projection = FixedPriorProjection(self.raw_prior_dim, prior_proj_dim)
        self.encoder2_projection = _fixed_projection(backbone.hidden_size, encoder_dim)
        self.scattering_descriptor = FixedECGScatteringDescriptor(num_leads=12)
        self.scattering_projection = _fixed_projection(
            self.scattering_descriptor.output_dim, wave_dim
        )
        self.classifier = StrictRankTBR(self.joint_dim, self.num_classes, lambda_reg)
        self.calibrator = LOR(
            num_classes=self.num_classes,
            delta_min_z=delta_min_z,
            delta_max_z=delta_max_z,
            delta_steps=delta_steps,
            enable_delta_tuning=enable_delta_tuning,
        )
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """FMSE: normalized anchor, prior, shallow encoder and wave branches."""
        if x.ndim != 3 or x.shape[0] == 0:
            raise ValueError("Expected a nonempty 3-D preprocessed ECG batch.")
        if isinstance(self.ptm_adapter, HuBERTBackbone):
            if x.shape[1] < 1 or x.shape[2] < 12 or x.shape[2] % 12:
                raise ValueError("HuBERT input is [B, crops, time_per_crop * 12].")
        elif x.shape[1] != 12 or x.shape[2] < 2500:
            raise ValueError("ECG-FM input is [B, 12, 2500 * crops].")
        folded, crops = self.ptm_adapter.fold_crops(x)
        pre_raw, encoder_raw = self.ptm_adapter._pre_and_encoder2_from_flat(folded)
        pre = F.normalize(self.ranpac_projection(pre_raw, raw_x=None), p=2, dim=1)
        pre = F.normalize(self.ptm_adapter.unfold_crop_features(pre, num_crops=crops), p=2, dim=1)
        shallow = F.normalize(self.encoder2_projection(encoder_raw), p=2, dim=1)
        shallow = F.normalize(
            self.ptm_adapter.unfold_crop_features(shallow, num_crops=crops), p=2, dim=1
        )
        wave_input = folded
        if isinstance(self.ptm_adapter, ECGFMBackbone):
            wave_input = folded.transpose(1, 2).reshape(folded.shape[0], -1)
        wave = F.normalize(
            self.scattering_projection(self.scattering_descriptor(wave_input)), p=2, dim=1
        )
        wave = F.normalize(self.ptm_adapter.unfold_crop_features(wave, num_crops=crops), p=2, dim=1)
        prior, _, _ = extract_prior_v2_batch(
            x, extractor=self.prior_extractor, expected_names=self.prior_names
        )
        prior = F.normalize(torch.nan_to_num(prior, nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=1)
        prior = F.normalize(self.prior_projection(prior), p=2, dim=1)
        return F.normalize(
            torch.cat(
                [pre, prior, self.expansion_weight * shallow, self.expansion_weight * wave], dim=1
            ),
            p=2,
            dim=1,
        )

    def _seen_ids(self):
        return self.classifier.revealed_mask.nonzero(as_tuple=False).flatten().tolist()

    @torch.no_grad()
    def update_session(self, loader, new_class_ids):
        """Consume this session once, then solve. Labels are full multi-hot vectors.

        Pass newly revealed class IDs; previous revealed classes stay observed.
        For a reusable loader, calling this twice will count the records twice.
        """
        seen = sorted(set(self._seen_ids()) | {operator.index(i) for i in new_class_ids})
        if not seen or min(seen) < 0 or max(seen) >= self.num_classes:
            raise ValueError("Provide valid class IDs for a nonempty revealed set.")
        device = self.classifier.W.device
        self.eval()
        consumed = False
        for x, y in loader:
            y = y.to(device)
            y = prepare_targets(y, self.num_classes)
            if y.ndim != 2 or y.shape[1] != self.num_classes or y.shape[0] != x.shape[0]:
                raise ValueError("Targets must be [batch, num_classes] or integer class IDs.")
            z = self.extract_features(x.to(device))
            self.classifier.update_statistics(z, y[:, seen].float(), seen)
            consumed = True
        if not consumed:
            raise ValueError("Session loader is empty.")
        self.classifier.solve_from_statistics(self.use_tbr, self.tbr_gamma, self.tbr_clip)

    @torch.no_grad()
    def calibrate(self, validation_loader):
        """Fit LOR on the current validation split and revealed targets only."""
        if not self.use_lor:
            return False
        self.eval()
        return self.calibrator.fit_from_loader(
            analytic_classifier=self.classifier,
            calibration_loader=validation_loader,
            feature_extractor=self.extract_features,
            score_fn=lambda z: self.classifier(F.normalize(z, p=2, dim=1)),
            device=self.classifier.W.device,
            seen_class_ids=self._seen_ids(),
        )

    @torch.no_grad()
    def forward(self, x):
        features = self.extract_features(x)
        # Clip linear classification scores before calibration.
        logits = F.linear(features, self.classifier.W.t(), self.classifier.bias)
        logits = torch.clamp(torch.nan_to_num(logits, nan=0.0), -30.0, 30.0)
        calibrated = logits
        if not self.training and self.use_lor and bool(self.calibrator.threshold_fitted_mask.any()):
            calibrated = self.calibrator.apply_logits(logits)
        return {
            "features": features,
            "logits": logits,
            "calibrated_logits": calibrated,
            "analytic_scores": torch.sigmoid(logits / max(self.temperature, 1e-6)),
            "pred_multilabel": (calibrated > 0).to(torch.int64),
            "seen_mask": self.classifier.revealed_mask.clone(),
        }
