from __future__ import annotations
import torch
from torch import nn


class _FrozenBackbone(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.hidden_size = int(hidden_size)
        self.segment_len = 2500
        self.backbone.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # FMSE must remain frozen, including dropout and normalization state.
        super().train(False)
        return self

    def unfold_crop_features(self, raw_features, *, num_crops):
        if num_crops <= 1:
            return raw_features
        return (
            raw_features.view(raw_features.shape[0] // num_crops, num_crops, -1).max(dim=1).values
        )


class HuBERTBackbone(_FrozenBackbone):

    def adapt_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() not in (2, 3):
            raise ValueError(f"HuBERT-ECG expects a 2-D or 3-D tensor, got shape {tuple(x.shape)}")
        return x

    def fold_crops(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        adapted = self.adapt_input(x)
        if adapted.dim() == 2:
            return (adapted, 1)
        batch, num_crops, length = adapted.shape
        return (adapted.reshape(batch * num_crops, length), num_crops)

    def _pre_encoder_sequence(self, x_folded: torch.Tensor) -> torch.Tensor:
        backbone = self.backbone
        features = backbone.feature_extractor(x_folded).transpose(1, 2)
        projected = backbone.feature_projection(features)
        hidden = projected[0] if isinstance(projected, tuple) else projected
        encoder = getattr(backbone, "encoder", None)
        if encoder is not None and hasattr(encoder, "pos_conv_embed"):
            hidden = hidden + encoder.pos_conv_embed(hidden)
        return hidden

    def _pre_and_encoder2_from_flat(
        self, x_folded: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            hidden = self._pre_encoder_sequence(x_folded)
            pre = hidden.mean(dim=1)
            layers = list(getattr(self.backbone.encoder, "layers", []))
            if len(layers) < 2:
                raise RuntimeError(
                    "Frozen multiscale expansion requires at least two HuBERT encoder layers."
                )
            for layer in layers[:2]:
                output = layer(hidden, attention_mask=None, output_attentions=False)
                hidden = output[0] if isinstance(output, tuple) else output
            encoder2 = hidden.mean(dim=1)
        return (pre, encoder2)


class ECGFMBackbone(_FrozenBackbone):

    def adapt_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"ECG-FM expects a 3-D tensor, got shape {tuple(x.shape)}")
        return x

    def fold_crops(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        adapted = self.adapt_input(x)
        batch, num_leads, length = adapted.shape
        if length == self.segment_len:
            return (adapted, 1)
        if length % self.segment_len != 0:
            raise ValueError(
                f"ECG-FM expects signal length divisible by {self.segment_len}, got {length}"
            )
        num_crops = length // self.segment_len
        folded = adapted.view(batch, num_leads, num_crops, self.segment_len)
        folded = folded.permute(0, 2, 1, 3).reshape(batch * num_crops, num_leads, self.segment_len)
        return (folded, num_crops)

    def _core_backbone(self):
        backbone = self.backbone
        if hasattr(backbone, "feature_extractor") and hasattr(backbone, "encoder"):
            return backbone
        if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "feature_extractor"):
            return backbone.encoder
        raise RuntimeError(
            "ECG-FM backbone does not expose the expected wav2vec-style feature extractor/encoder stack."
        )

    def _encoder_module(self):
        core = self._core_backbone()
        encoder = getattr(core, "encoder", None)
        if encoder is None:
            raise RuntimeError(
                "ECG-FM backbone does not expose an encoder module for FMSE encoder2 extraction."
            )
        return encoder

    def _extract_pre_encoder_pos_sequence_flat(self, x_folded: torch.Tensor) -> torch.Tensor:
        core = self._core_backbone()
        features = core.feature_extractor(x_folded)
        features = features.transpose(1, 2)
        if hasattr(core, "layer_norm"):
            features = core.layer_norm(features)
        hidden = features
        if hasattr(core, "post_extract_proj") and core.post_extract_proj is not None:
            hidden = core.post_extract_proj(hidden)
        if hasattr(core, "dropout_input"):
            hidden = core.dropout_input(hidden)
        if hasattr(core, "conv_pos"):
            hidden = hidden + core.conv_pos(hidden, channel_first=False)
        return hidden

    def _pre_and_encoder2_from_flat(
        self, x_folded: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            hidden = self._extract_pre_encoder_pos_sequence_flat(x_folded)
            pre = hidden.mean(dim=1)
            encoder_layers = list(getattr(self._encoder_module(), "layers", []))
            if len(encoder_layers) < 2:
                raise RuntimeError("ECG-FM FMSE requires at least two encoder layers.")
            hidden_t = hidden.transpose(0, 1)
            for layer in encoder_layers[:2]:
                layer_output = layer(hidden_t, self_attn_padding_mask=None, self_attn_mask=None)
                hidden_t = layer_output[0] if isinstance(layer_output, tuple) else layer_output
            encoder2 = hidden_t.transpose(0, 1).mean(dim=1)
        return (pre, encoder2)
