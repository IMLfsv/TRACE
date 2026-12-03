# TRACE

Core implementation of continual learning for pretrained ECG foundation models, supporting HuBERT-ECG and ECG-FM.

TRACE constructs representations using frozen multibranch feature expansion (FMSE), accumulates label-specific statistics under strict future-label masking, solves the analytic classifier with Rank-TBR, and calibrates decision thresholds with LOR.

## Code Structure

| File | Function |
|---|---|
| `model.py` | Feature fusion, session updates, calibration, and prediction |
| `backbone.py` | HuBERT-ECG and ECG-FM backbone interfaces |
| `features.py` | ECG priors, fixed random projections, and multiscale waveform features |
| `classifier.py` | Strict label masking, statistics accumulation, and Rank-TBR solving |
| `calibration.py` | LOR threshold calibration |

## Requirements

Python >= 3.10. Install the core dependencies from the project directory:

```bash
pip install -r requirements.txt
```

Load pretrained models in their respective frameworks and connect them through `HuBERTBackbone` or `ECGFMBackbone`. Data preprocessing, pretrained weights, and experiment orchestration are supplied by the caller.

## Input Format

| Backbone | Input Shape | Typical Input |
|---|---|---|
| HuBERT-ECG | `[batch, crops, crop_time * 12]` | `[B, 2, 6000]` |
| ECG-FM | `[batch, 12, 2500 * crops]` | `[B, 12, 5000]` |

- Lead order: `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`.
- Each HuBERT-ECG crop is flattened in time-major, lead-minor order. Crops are concatenated along the time axis when reconstructing signals for prior extraction.
- `prior_fs` must match the sampling rate of the reconstructed input signal. Its default is 100 Hz.
- Targets are multi-hot matrices of shape `[batch, num_classes]`. Integer class IDs are also supported for single-label tasks.
- Inputs use float32 by default and must be on the same device as the model. Backbones remain frozen and in evaluation mode.
