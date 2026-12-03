from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
import math
import logging
import numpy as np
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)
DEFAULT_LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


@dataclass
class PriorV2ExtractionResult:
    prior_value: np.ndarray
    prior_mask: np.ndarray
    prior_names: List[str]


class ECGPriorExtractorV2:
    """ECG rhythm, morphology, lead-relation and signal-quality descriptors.

    Descriptor groups:
    - lead-wise global statistics
    - R-peak anchored rhythm / interval features
    - median-beat QRS / ST-T morphology features
    - lead-relation / axis features
    - extraction quality / missingness metadata
    """

    def __init__(
        self,
        fs: int,
        lead_names: Optional[Sequence[str]] = None,
        baseline_window_sec: float = 0.2,
        min_rr_sec: float = 0.25,
        max_rr_sec: float = 2.0,
    ):
        self.fs = int(fs)
        self.lead_names = tuple(lead_names or DEFAULT_LEAD_NAMES)
        self.num_leads = len(self.lead_names)
        self.lead_to_idx = {name: idx for idx, name in enumerate(self.lead_names)}
        self.baseline_window = max(3, int(round(self.fs * float(baseline_window_sec))))
        self.min_rr_samples = max(1, int(round(self.fs * float(min_rr_sec))))
        self.max_rr_sec = float(max_rr_sec)

    def extract(self, ecg: np.ndarray) -> PriorV2ExtractionResult:
        ecg = self._prepare_ecg(ecg)
        ecg_clean = self.preprocess(ecg)
        r_peaks, r_quality = self.detect_rpeaks(ecg_clean)
        median_beat, beat_quality = self.build_median_beat(ecg_clean, r_peaks)
        fid, fid_quality = self.delineate(median_beat)
        features: "OrderedDict[str, float]" = OrderedDict()
        masks: "OrderedDict[str, float]" = OrderedDict()
        self.add_global_stats(features, masks, ecg_clean)
        self.add_interval_features(features, masks, r_peaks, fid)
        self.add_morphology_features(features, masks, median_beat, fid)
        self.add_st_t_features(features, masks, median_beat, fid)
        self.add_axis_and_lead_relation_features(features, masks, median_beat, fid)
        self.add_quality_features(
            features, masks, ecg_clean, r_peaks, fid, r_quality, beat_quality, fid_quality
        )
        prior_value, prior_mask, prior_names = self.vectorize(features, masks)
        return PriorV2ExtractionResult(
            prior_value=prior_value, prior_mask=prior_mask, prior_names=prior_names
        )

    def preprocess(self, ecg: np.ndarray) -> np.ndarray:
        ecg = np.asarray(ecg, dtype=np.float32)
        if ecg.ndim != 2 or ecg.shape[0] != self.num_leads:
            raise ValueError(f"Expected ECG shape [{self.num_leads}, T], got {tuple(ecg.shape)}")
        ecg = np.nan_to_num(ecg, nan=0.0, posinf=0.0, neginf=0.0)
        detrended = np.empty_like(ecg)
        for lead_idx in range(self.num_leads):
            lead = ecg[lead_idx]
            baseline = self._moving_average(lead, self.baseline_window)
            detrended[lead_idx] = lead - baseline
        return detrended

    def detect_rpeaks(self, ecg_clean: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        anchor_signal, anchor_name = self._choose_anchor_signal(ecg_clean)
        signal = anchor_signal - float(np.median(anchor_signal))
        signal_std = float(np.std(signal))
        if signal_std < 1e-06:
            return (
                np.zeros(0, dtype=np.int64),
                {
                    "anchor_lead": anchor_name,
                    "anchor_std": signal_std,
                    "threshold": 0.0,
                    "quality": 0.0,
                },
            )
        normalized = signal / (signal_std + 1e-06)
        positive = np.clip(normalized, a_min=0.0, a_max=None)
        local_mean = self._moving_average(positive, max(3, int(round(self.fs * 0.08))))
        enhanced = 0.6 * positive + 0.4 * local_mean
        threshold = max(0.35, float(np.percentile(enhanced, 92)))
        candidate_mask = (
            (enhanced[1:-1] > enhanced[:-2])
            & (enhanced[1:-1] >= enhanced[2:])
            & (enhanced[1:-1] >= threshold)
        )
        candidate_idx = np.nonzero(candidate_mask)[0] + 1
        peaks: List[int] = []
        scores: List[float] = []
        for idx in candidate_idx.tolist():
            score = float(enhanced[idx])
            if not peaks:
                peaks.append(idx)
                scores.append(score)
                continue
            if idx - peaks[-1] < self.min_rr_samples:
                if score > scores[-1]:
                    peaks[-1] = idx
                    scores[-1] = score
                continue
            peaks.append(idx)
            scores.append(score)
        r_peaks = np.asarray(peaks, dtype=np.int64)
        rr = np.diff(r_peaks) / max(float(self.fs), 1.0)
        valid_rr = rr[(rr >= 0.25) & (rr <= self.max_rr_sec)]
        rr_valid_ratio = float(valid_rr.size / max(rr.size, 1))
        quality = 0.0
        if r_peaks.size >= 3:
            quality = min(1.0, 0.4 + 0.3 * rr_valid_ratio + 0.3 * min(1.0, signal_std / 0.15))
        return (
            r_peaks,
            {
                "anchor_lead": anchor_name,
                "anchor_std": signal_std,
                "threshold": threshold,
                "quality": quality,
                "rpeak_count": float(r_peaks.size),
                "rr_valid_ratio": rr_valid_ratio,
            },
        )

    def build_median_beat(
        self, ecg_clean: np.ndarray, r_peaks: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        left = int(round(0.3 * self.fs))
        right = int(round(0.55 * self.fs))
        width = left + right
        beats: List[np.ndarray] = []
        for r in r_peaks.tolist():
            start = r - left
            end = r + right
            if start < 0 or end > ecg_clean.shape[1]:
                continue
            beat = ecg_clean[:, start:end]
            if beat.shape[1] != width:
                continue
            beats.append(beat)
        if not beats:
            return (
                np.zeros((self.num_leads, width), dtype=np.float32),
                {
                    "beat_count": 0.0,
                    "median_beat_available": 0.0,
                    "window_left": float(left),
                    "window_right": float(right),
                },
            )
        beat_stack = np.stack(beats, axis=0)
        median_beat = np.median(beat_stack, axis=0).astype(np.float32)
        beat_quality = float(min(1.0, beat_stack.shape[0] / 8.0))
        return (
            median_beat,
            {
                "beat_count": float(beat_stack.shape[0]),
                "median_beat_available": 1.0,
                "window_left": float(left),
                "window_right": float(right),
                "quality": beat_quality,
            },
        )

    def delineate(self, median_beat: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
        beat_len = median_beat.shape[1]
        r0 = int(round(0.3 * self.fs))
        fid: Dict[str, float] = {
            "p_on": np.nan,
            "p_peak": np.nan,
            "p_off": np.nan,
            "qrs_on": np.nan,
            "q_peak": np.nan,
            "r_peak": float(r0),
            "s_peak": np.nan,
            "qrs_off": np.nan,
            "t_on": np.nan,
            "t_peak": np.nan,
            "t_off": np.nan,
        }
        if beat_len == 0 or np.allclose(median_beat, 0.0):
            return (fid, {"quality": 0.0, "missing_rate": 1.0})
        vm = np.sqrt(np.mean(median_beat.astype(np.float64) ** 2, axis=0))
        local_baseline = float(
            np.median(vm[max(0, r0 - int(0.1 * self.fs)) : max(1, r0 - int(0.02 * self.fs))])
        )
        qrs_left = max(0, r0 - int(round(0.08 * self.fs)))
        qrs_right = min(beat_len, r0 + int(round(0.1 * self.fs)))
        qrs_seg = vm[qrs_left:qrs_right]
        if qrs_seg.size > 0:
            qrs_peak_local = int(np.argmax(qrs_seg))
            r0 = qrs_left + qrs_peak_local
            fid["r_peak"] = float(r0)
        qrs_window = vm[qrs_left:qrs_right]
        qrs_energy_threshold = local_baseline + 0.15 * float(
            np.max(qrs_window) - local_baseline + 1e-06
        )
        qrs_on = self._search_left_threshold(vm, r0, qrs_left, qrs_energy_threshold)
        qrs_off = self._search_right_threshold(vm, r0, qrs_right - 1, qrs_energy_threshold)
        fid["qrs_on"] = float(qrs_on)
        fid["qrs_off"] = float(qrs_off)
        anchor_lead_idx = self.lead_to_idx.get("II", 1 if self.num_leads > 1 else 0)
        anchor = median_beat[anchor_lead_idx]
        qrs_slice = anchor[qrs_on : max(qrs_on + 1, qrs_off)]
        if qrs_slice.size > 0:
            q_peak = qrs_on + int(
                np.argmin(qrs_slice[: max(1, min(qrs_slice.size, int(0.06 * self.fs)))])
            )
            s_search_start = min(qrs_slice.size - 1, max(0, int(0.01 * self.fs)))
            s_peak = (
                qrs_on + s_search_start + int(np.argmin(qrs_slice[s_search_start:]))
                if qrs_slice[s_search_start:].size > 0
                else qrs_on
            )
            fid["q_peak"] = float(q_peak)
            fid["s_peak"] = float(s_peak)
        t_start = min(beat_len - 1, qrs_off + int(round(0.08 * self.fs)))
        t_end = min(beat_len, qrs_off + int(round(0.45 * self.fs)))
        if t_end > t_start + 2:
            t_seg = anchor[t_start:t_end]
            baseline = self._baseline_from_pre_qrs(anchor, r0)
            t_peak = t_start + int(np.argmax(np.abs(t_seg - baseline)))
            fid["t_peak"] = float(t_peak)
            t_threshold = abs(anchor[t_peak] - baseline) * 0.2 + 1e-06
            t_on = self._search_left_abs_threshold(anchor - baseline, t_peak, t_start, t_threshold)
            t_off = self._search_right_abs_threshold(
                anchor - baseline, t_peak, t_end - 1, t_threshold
            )
            fid["t_on"] = float(t_on)
            fid["t_off"] = float(t_off)
        valid_count = sum((float(not math.isnan(fid[k])) for k in fid if k != "r_peak"))
        total_count = max(len(fid) - 1, 1)
        quality = valid_count / float(total_count)
        return (fid, {"quality": quality, "missing_rate": 1.0 - quality})

    def add_global_stats(
        self, features: OrderedDict, masks: OrderedDict, ecg_clean: np.ndarray
    ) -> None:
        stats = ("mean", "std", "peak_to_peak", "rms", "mean_abs_diff")
        for lead_idx, lead_name in enumerate(self.lead_names):
            x = ecg_clean[lead_idx]
            values = {
                "mean": float(np.mean(x)),
                "std": float(np.std(x)),
                "peak_to_peak": float(np.max(x) - np.min(x)),
                "rms": float(np.sqrt(np.mean(x * x) + 1e-12)),
                "mean_abs_diff": float(np.mean(np.abs(np.diff(x)))) if x.size > 1 else 0.0,
            }
            for stat_name in stats:
                self._add_feature(
                    features, masks, f"{lead_name}_{stat_name}", values[stat_name], valid=True
                )

    def add_interval_features(
        self, features: OrderedDict, masks: OrderedDict, r_peaks: np.ndarray, fid: Dict[str, float]
    ) -> None:
        rr = np.diff(r_peaks) / max(float(self.fs), 1.0)
        rr_ms = rr * 1000.0
        hr = 60.0 / np.median(rr) if rr.size > 0 else np.nan
        self._add_feature(features, masks, "HR", hr, valid=rr.size > 0)
        self._add_feature(
            features,
            masks,
            "RR_mean",
            np.mean(rr_ms) if rr_ms.size > 0 else np.nan,
            valid=rr_ms.size > 0,
        )
        self._add_feature(
            features,
            masks,
            "RR_std",
            np.std(rr_ms) if rr_ms.size > 0 else np.nan,
            valid=rr_ms.size > 0,
        )
        rr_cv = np.std(rr) / (np.mean(rr) + 1e-06) if rr.size > 0 else np.nan
        self._add_feature(features, masks, "RR_cv", rr_cv, valid=rr.size > 0)
        qrs_on = self._fid_int(fid, "qrs_on")
        qrs_off = self._fid_int(fid, "qrs_off")
        t_off = self._fid_int(fid, "t_off")
        qrs_duration = (
            (qrs_off - qrs_on) / self.fs * 1000.0
            if qrs_on is not None and qrs_off is not None
            else np.nan
        )
        qt_interval = (
            (t_off - qrs_on) / self.fs * 1000.0
            if qrs_on is not None and t_off is not None
            else np.nan
        )
        self._add_feature(
            features, masks, "QRS_duration", qrs_duration, valid=not np.isnan(qrs_duration)
        )
        self._add_feature(
            features, masks, "QT_interval", qt_interval, valid=not np.isnan(qt_interval)
        )
        rr_sec = float(np.median(rr)) if rr.size > 0 else np.nan
        if not np.isnan(qt_interval) and rr_sec > 1e-06:
            qt_sec = qt_interval / 1000.0
            qtc_bazett = qt_sec / math.sqrt(rr_sec)
            qtc_fridericia = qt_sec / rr_sec ** (1.0 / 3.0)
        else:
            qtc_bazett = np.nan
            qtc_fridericia = np.nan
        self._add_feature(features, masks, "QTc_Bazett", qtc_bazett, valid=not np.isnan(qtc_bazett))
        self._add_feature(
            features, masks, "QTc_Fridericia", qtc_fridericia, valid=not np.isnan(qtc_fridericia)
        )

    def add_morphology_features(
        self,
        features: OrderedDict,
        masks: OrderedDict,
        median_beat: np.ndarray,
        fid: Dict[str, float],
    ) -> None:
        qrs_on = self._fid_int(fid, "qrs_on")
        qrs_off = self._fid_int(fid, "qrs_off")
        t_on = self._fid_int(fid, "t_on")
        t_off = self._fid_int(fid, "t_off")
        t_peak = self._fid_int(fid, "t_peak")
        if qrs_on is None or qrs_off is None:
            return
        for lead_idx, lead_name in enumerate(self.lead_names):
            x = median_beat[lead_idx]
            baseline = self._baseline_from_pre_qrs(
                x, self._fid_int(fid, "r_peak") or int(round(0.3 * self.fs))
            )
            qrs = x[qrs_on:qrs_off] - baseline
            if qrs.size == 0:
                continue
            qrs_max_amp = float(np.max(qrs))
            qrs_min_amp = float(np.min(qrs))
            qrs_ptp = qrs_max_amp - qrs_min_amp
            qrs_abs_peak = float(np.max(np.abs(qrs)))
            qrs_area = float(np.sum(np.abs(qrs)) / self.fs)
            qrs_net_area = float(np.sum(qrs) / self.fs)
            qrs_energy = float(np.mean(qrs * qrs))
            qrs_pos_area = float(np.sum(np.maximum(qrs, 0.0)) / self.fs)
            qrs_neg_area = float(np.sum(np.abs(np.minimum(qrs, 0.0))) / self.fs)
            rs_ratio = max(qrs_max_amp, 0.0) / (abs(min(qrs_min_amp, 0.0)) + 1e-06)
            self._add_feature(features, masks, f"{lead_name}_QRS_max_amp", qrs_max_amp)
            self._add_feature(features, masks, f"{lead_name}_QRS_min_amp", qrs_min_amp)
            self._add_feature(features, masks, f"{lead_name}_QRS_peak_to_peak", qrs_ptp)
            self._add_feature(features, masks, f"{lead_name}_QRS_abs_peak", qrs_abs_peak)
            self._add_feature(features, masks, f"{lead_name}_QRS_area", qrs_area)
            self._add_feature(features, masks, f"{lead_name}_QRS_net_area", qrs_net_area)
            self._add_feature(features, masks, f"{lead_name}_QRS_energy", qrs_energy)
            self._add_feature(features, masks, f"{lead_name}_QRS_pos_area", qrs_pos_area)
            self._add_feature(features, masks, f"{lead_name}_QRS_neg_area", qrs_neg_area)
            self._add_feature(features, masks, f"{lead_name}_RS_ratio", rs_ratio)
            if t_on is not None and t_off is not None and (t_off > t_on):
                t_seg = x[t_on:t_off] - baseline
                t_amp = (
                    float(x[t_peak] - baseline)
                    if t_peak is not None
                    else float(np.max(np.abs(t_seg))) * float(np.sign(np.sum(t_seg) + 1e-06))
                )
                t_area = float(np.sum(np.abs(t_seg)) / self.fs)
                t_net_area = float(np.sum(t_seg) / self.fs)
                t_energy = float(np.mean(t_seg * t_seg))
                t_polarity = float(np.sign(t_net_area))
                if t_peak is not None and t_on < t_peak < t_off:
                    left = x[t_on:t_peak] - baseline
                    right = x[t_peak:t_off] - baseline
                    left_area = float(np.sum(np.abs(left)) / self.fs) if left.size > 0 else 0.0
                    right_area = float(np.sum(np.abs(right)) / self.fs) if right.size > 0 else 0.0
                    t_symmetry = (left_area - right_area) / (left_area + right_area + 1e-06)
                else:
                    t_symmetry = np.nan
                self._add_feature(features, masks, f"{lead_name}_T_amp", t_amp)
                self._add_feature(features, masks, f"{lead_name}_T_area", t_area)
                self._add_feature(features, masks, f"{lead_name}_T_net_area", t_net_area)
                self._add_feature(features, masks, f"{lead_name}_T_energy", t_energy)
                self._add_feature(features, masks, f"{lead_name}_T_polarity", t_polarity)
                self._add_feature(
                    features,
                    masks,
                    f"{lead_name}_T_symmetry",
                    t_symmetry,
                    valid=not np.isnan(t_symmetry),
                )

    def add_st_t_features(
        self,
        features: OrderedDict,
        masks: OrderedDict,
        median_beat: np.ndarray,
        fid: Dict[str, float],
    ) -> None:
        qrs_off = self._fid_int(fid, "qrs_off")
        t_on = self._fid_int(fid, "t_on")
        if qrs_off is None:
            return
        j40 = qrs_off + int(round(0.04 * self.fs))
        j60 = qrs_off + int(round(0.06 * self.fs))
        j80 = qrs_off + int(round(0.08 * self.fs))
        for lead_idx, lead_name in enumerate(self.lead_names):
            x = median_beat[lead_idx]
            r0 = self._fid_int(fid, "r_peak") or int(round(0.3 * self.fs))
            baseline = self._baseline_from_pre_qrs(x, r0)
            st_j40 = self._safe_index_value(x, j40) - baseline
            st_j60 = self._safe_index_value(x, j60) - baseline
            st_j80 = self._safe_index_value(x, j80) - baseline
            st_slope = (
                (st_j80 - st_j40) / 0.04 if np.isfinite(st_j40) and np.isfinite(st_j80) else np.nan
            )
            self._add_feature(
                features, masks, f"{lead_name}_ST_J40", st_j40, valid=np.isfinite(st_j40)
            )
            self._add_feature(
                features, masks, f"{lead_name}_ST_J60", st_j60, valid=np.isfinite(st_j60)
            )
            self._add_feature(
                features, masks, f"{lead_name}_ST_J80", st_j80, valid=np.isfinite(st_j80)
            )
            self._add_feature(
                features, masks, f"{lead_name}_ST_slope", st_slope, valid=np.isfinite(st_slope)
            )
            if t_on is not None and t_on > qrs_off:
                st_seg = x[qrs_off:t_on] - baseline
                st_area = float(np.sum(np.abs(st_seg)) / self.fs)
                st_net_area = float(np.sum(st_seg) / self.fs)
                self._add_feature(features, masks, f"{lead_name}_ST_area", st_area)
                self._add_feature(features, masks, f"{lead_name}_ST_net_area", st_net_area)

    def add_axis_and_lead_relation_features(
        self,
        features: OrderedDict,
        masks: OrderedDict,
        median_beat: np.ndarray,
        fid: Dict[str, float],
    ) -> None:
        qrs_net = {
            lead: self._feature_value(features, f"{lead}_QRS_net_area") for lead in self.lead_names
        }
        t_net = {
            lead: self._feature_value(features, f"{lead}_T_net_area") for lead in self.lead_names
        }
        qrs_axis = self._axis_from_leads(qrs_net.get("I"), qrs_net.get("aVF"))
        t_axis = self._axis_from_leads(t_net.get("I"), t_net.get("aVF"))
        qrs_t_angle = np.nan
        if np.isfinite(qrs_axis) and np.isfinite(t_axis):
            diff = abs(qrs_axis - t_axis)
            qrs_t_angle = min(diff, 360.0 - diff)
        self._add_feature(features, masks, "QRS_axis", qrs_axis, valid=np.isfinite(qrs_axis))
        self._add_feature(features, masks, "T_axis", t_axis, valid=np.isfinite(t_axis))
        self._add_feature(
            features, masks, "QRS_T_angle", qrs_t_angle, valid=np.isfinite(qrs_t_angle)
        )
        self._add_feature(
            features,
            masks,
            "V1_V6_QRS_contrast",
            qrs_net.get("V1", np.nan) - qrs_net.get("V6", np.nan),
            valid=np.isfinite(qrs_net.get("V1", np.nan)) and np.isfinite(qrs_net.get("V6", np.nan)),
        )
        self._add_feature(
            features,
            masks,
            "I_III_QRS_contrast",
            qrs_net.get("I", np.nan) - qrs_net.get("III", np.nan),
            valid=np.isfinite(qrs_net.get("I", np.nan)) and np.isfinite(qrs_net.get("III", np.nan)),
        )
        self._add_feature(
            features,
            masks,
            "aVL_aVR_QRS_contrast",
            qrs_net.get("aVL", np.nan) - qrs_net.get("aVR", np.nan),
            valid=np.isfinite(qrs_net.get("aVL", np.nan))
            and np.isfinite(qrs_net.get("aVR", np.nan)),
        )
        v_leads = [
            lead
            for lead in ("V1", "V2", "V3", "V4", "V5", "V6")
            if f"{lead}_QRS_max_amp" in features
        ]
        if len(v_leads) == 6:
            r_values = np.asarray(
                [self._feature_value(features, f"{lead}_QRS_max_amp") for lead in v_leads],
                dtype=np.float64,
            )
            if np.all(np.isfinite(r_values)):
                idx = np.arange(r_values.size, dtype=np.float64)
                slope = self._linear_slope(idx, r_values)
                progression_range = float(np.max(r_values) - np.min(r_values))
                monotonicity = float(np.mean(np.diff(r_values) >= 0.0))
                self._add_feature(features, masks, "R_progression_slope", slope)
                self._add_feature(features, masks, "R_progression_range", progression_range)
                self._add_feature(features, masks, "R_progression_monotonicity", monotonicity)
        inferior_st = [
            self._feature_value(features, f"{lead}_ST_J60")
            for lead in ("II", "III", "aVF")
            if f"{lead}_ST_J60" in features
        ]
        if inferior_st:
            st_arr = np.asarray(inferior_st, dtype=np.float64)
            self._add_feature(features, masks, "inferior_ST_mean", float(np.mean(st_arr)))
            self._add_feature(features, masks, "inferior_ST_max", float(np.max(st_arr)))
            self._add_feature(features, masks, "inferior_ST_min", float(np.min(st_arr)))
            self._add_feature(features, masks, "inferior_ST_std", float(np.std(st_arr)))
        lateral_inv = self._count_negative_polarity(features, ("I", "aVL", "V5", "V6"))
        anterior_inv = self._count_negative_polarity(features, ("V1", "V2", "V3", "V4"))
        self._add_feature(features, masks, "lateral_T_inversion_count", float(lateral_inv))
        self._add_feature(features, masks, "anterior_T_inversion_count", float(anterior_inv))

    def add_quality_features(
        self,
        features: OrderedDict,
        masks: OrderedDict,
        ecg_clean: np.ndarray,
        r_peaks: np.ndarray,
        fid: Dict[str, float],
        r_quality: Dict[str, float],
        beat_quality: Dict[str, float],
        fid_quality: Dict[str, float],
    ) -> None:
        rr = np.diff(r_peaks) / max(float(self.fs), 1.0)
        self._add_feature(features, masks, "quality_rpeak_count", float(r_peaks.size))
        self._add_feature(
            features,
            masks,
            "quality_rr_mean",
            float(np.mean(rr)) if rr.size > 0 else np.nan,
            valid=rr.size > 0,
        )
        self._add_feature(
            features,
            masks,
            "quality_rr_std",
            float(np.std(rr)) if rr.size > 0 else np.nan,
            valid=rr.size > 0,
        )
        rr_cv = float(np.std(rr) / (np.mean(rr) + 1e-06)) if rr.size > 0 else np.nan
        self._add_feature(features, masks, "quality_rr_cv", rr_cv, valid=rr.size > 0)
        self._add_feature(
            features, masks, "quality_rpeak_detection", float(r_quality.get("quality", 0.0))
        )
        self._add_feature(
            features, masks, "quality_median_beat", float(beat_quality.get("quality", 0.0))
        )
        self._add_feature(
            features, masks, "quality_fiducial", float(fid_quality.get("quality", 0.0))
        )
        self._add_feature(
            features,
            masks,
            "quality_fiducial_missing_rate",
            float(fid_quality.get("missing_rate", 1.0)),
        )
        self._add_feature(
            features,
            masks,
            "quality_p_missing",
            1.0 if self._fid_int(fid, "p_peak") is None else 0.0,
        )
        self._add_feature(
            features,
            masks,
            "quality_qrs_missing",
            (
                1.0
                if self._fid_int(fid, "qrs_on") is None or self._fid_int(fid, "qrs_off") is None
                else 0.0
            ),
        )
        self._add_feature(
            features,
            masks,
            "quality_t_missing",
            (
                1.0
                if self._fid_int(fid, "t_peak") is None or self._fid_int(fid, "t_off") is None
                else 0.0
            ),
        )
        lead_std = np.std(ecg_clean, axis=1)
        flatline_count = int(np.sum(lead_std < 0.0001))
        self._add_feature(features, masks, "quality_flatline_lead_count", float(flatline_count))
        high_noise_scores = []
        baseline_scores = []
        noisy_count = 0
        for lead_idx in range(self.num_leads):
            lead = ecg_clean[lead_idx]
            hf = lead - self._moving_average(lead, max(3, int(round(self.fs * 0.04))))
            lf = self._moving_average(lead, max(3, int(round(self.fs * 0.5))))
            total_std = float(np.std(lead)) + 1e-06
            high_noise = float(np.std(hf) / total_std)
            baseline_wander = float(np.std(lf) / total_std)
            high_noise_scores.append(high_noise)
            baseline_scores.append(baseline_wander)
            if high_noise > 0.8:
                noisy_count += 1
        self._add_feature(features, masks, "quality_high_noise_lead_count", float(noisy_count))
        self._add_feature(
            features,
            masks,
            "quality_highfreq_noise_score",
            float(np.mean(high_noise_scores)) if high_noise_scores else np.nan,
            valid=bool(high_noise_scores),
        )
        self._add_feature(
            features,
            masks,
            "quality_baseline_wander_score",
            float(np.mean(baseline_scores)) if baseline_scores else np.nan,
            valid=bool(baseline_scores),
        )

    def vectorize(
        self, features: OrderedDict, masks: OrderedDict
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        names = list(features.keys())
        prior_value = np.asarray([features[name] for name in names], dtype=np.float32)
        prior_mask = np.asarray([masks[name] for name in names], dtype=np.float32)
        return (prior_value, prior_mask, names)

    def _prepare_ecg(self, ecg: np.ndarray) -> np.ndarray:
        ecg = np.asarray(ecg, dtype=np.float32)
        if ecg.ndim != 2:
            raise ValueError(f"Expected ECG with 2 dimensions, got {ecg.ndim}")
        if ecg.shape[0] == self.num_leads:
            return ecg
        if ecg.shape[1] == self.num_leads:
            return ecg.T
        raise ValueError(
            f"Expected ECG to contain {self.num_leads} leads, got shape {tuple(ecg.shape)}"
        )

    def _choose_anchor_signal(self, ecg_clean: np.ndarray) -> Tuple[np.ndarray, str]:
        candidate_names = [name for name in ("II", "V2", "V5") if name in self.lead_to_idx]
        best_name = (
            candidate_names[0] if candidate_names else self.lead_names[min(1, self.num_leads - 1)]
        )
        best_signal = ecg_clean[self.lead_to_idx[best_name]]
        best_score = float(np.std(best_signal))
        for name in candidate_names[1:]:
            signal = ecg_clean[self.lead_to_idx[name]]
            score = float(np.std(signal))
            if score > best_score:
                best_name, best_signal, best_score = (name, signal, score)
        vm = np.sqrt(np.mean(ecg_clean**2, axis=0))
        vm_score = float(np.std(vm))
        if vm_score > 1.1 * best_score:
            return (vm.astype(np.float32), "VM")
        return (best_signal.astype(np.float32), best_name)

    def _moving_average(self, x: np.ndarray, window: int) -> np.ndarray:
        window = max(1, int(window))
        if window <= 1:
            return x.astype(np.float32, copy=True)
        kernel = np.ones(window, dtype=np.float32) / float(window)
        padded = np.pad(x.astype(np.float32), (window // 2, window - 1 - window // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def _baseline_from_pre_qrs(self, beat_lead: np.ndarray, r0: int) -> float:
        start = max(0, r0 - int(round(0.08 * self.fs)))
        end = max(start + 1, r0 - int(round(0.02 * self.fs)))
        return float(np.median(beat_lead[start:end]))

    def _search_left_threshold(
        self, signal: np.ndarray, center: int, left_bound: int, threshold: float
    ) -> int:
        idx = center
        while idx > left_bound and signal[idx] >= threshold:
            idx -= 1
        return idx

    def _search_right_threshold(
        self, signal: np.ndarray, center: int, right_bound: int, threshold: float
    ) -> int:
        idx = center
        while idx < right_bound and signal[idx] >= threshold:
            idx += 1
        return idx

    def _search_left_abs_threshold(
        self, signal: np.ndarray, center: int, left_bound: int, threshold: float
    ) -> int:
        idx = center
        while idx > left_bound and abs(signal[idx]) >= threshold:
            idx -= 1
        return idx

    def _search_right_abs_threshold(
        self, signal: np.ndarray, center: int, right_bound: int, threshold: float
    ) -> int:
        idx = center
        while idx < right_bound and abs(signal[idx]) >= threshold:
            idx += 1
        return idx

    def _safe_index_value(self, x: np.ndarray, idx: int) -> float:
        if idx < 0 or idx >= x.shape[0]:
            return np.nan
        return float(x[idx])

    def _feature_value(self, features: OrderedDict, name: str) -> float:
        value = features.get(name, np.nan)
        return float(value) if value is not None else np.nan

    def _axis_from_leads(self, lead_i: float, lead_avf: float) -> float:
        if not np.isfinite(lead_i) or not np.isfinite(lead_avf):
            return np.nan
        axis = math.degrees(math.atan2(float(lead_avf), float(lead_i)))
        return float(axis)

    def _linear_slope(self, x: np.ndarray, y: np.ndarray) -> float:
        x_centered = x - np.mean(x)
        denom = float(np.sum(x_centered * x_centered)) + 1e-12
        return float(np.sum(x_centered * (y - np.mean(y))) / denom)

    def _count_negative_polarity(self, features: OrderedDict, leads: Sequence[str]) -> int:
        count = 0
        for lead in leads:
            key = f"{lead}_T_polarity"
            value = self._feature_value(features, key)
            if np.isfinite(value) and value < 0:
                count += 1
        return count

    def _fid_int(self, fid: Dict[str, float], key: str) -> Optional[int]:
        value = fid.get(key, np.nan)
        if value is None or not np.isfinite(value):
            return None
        return int(round(float(value)))

    def _add_feature(
        self, features: OrderedDict, masks: OrderedDict, name: str, value: float, valid: bool = True
    ) -> None:
        if value is None or not np.isfinite(value):
            features[name] = 0.0
            masks[name] = 0.0
        else:
            features[name] = float(value)
            masks[name] = 1.0 if valid else 0.0


def extract_ecg_prior_v2(
    ecg: np.ndarray, fs: int, lead_names: Optional[Sequence[str]] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    extractor = ECGPriorExtractorV2(fs=fs, lead_names=lead_names)
    result = extractor.extract(ecg)
    return (result.prior_value, result.prior_mask, result.prior_names)


class FixedPriorProjection(nn.Module):
    """Fixed random projection for prior-v2 descriptors used in joint analytic readout."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.weight = nn.Parameter(torch.randn(self.in_dim, self.out_dim), requires_grad=False)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_zeros(x.shape[0], self.out_dim)
        proj = x @ self.weight.to(device=x.device, dtype=x.dtype)
        proj = torch.nan_to_num(proj, nan=0.0, posinf=0.0, neginf=0.0)
        return F.normalize(proj, p=2, dim=1)


def infer_prior_v2_schema(
    *, fs: int, lead_names: Optional[Sequence[str]] = None, signal_len: int = 5000
) -> Tuple[int, List[str]]:
    extractor = ECGPriorExtractorV2(fs=fs, lead_names=lead_names)
    dummy = np.zeros((len(extractor.lead_names), int(signal_len)), dtype=np.float32)
    result = extractor.extract(dummy)
    return (int(result.prior_value.shape[0]), list(result.prior_names))


def extract_prior_v2_batch(
    x_10s: torch.Tensor,
    *,
    extractor: ECGPriorExtractorV2,
    expected_names: Optional[Sequence[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Extract prior-v2 values for a batch and align feature order by name.

    Returns masked prior values (`value * mask`) and raw masks.
    """
    if x_10s.ndim != 3:
        raise ValueError(f"Expected [B, C, T] or [B, T, C], got shape {tuple(x_10s.shape)}")
    samples = x_10s.detach().float().cpu().numpy()
    base_names = list(expected_names) if expected_names is not None else None
    value_rows: List[np.ndarray] = []
    mask_rows: List[np.ndarray] = []
    for sample in samples:
        recovered = _recover_signal_for_prior_v2(sample, num_leads=extractor.num_leads)
        result = extractor.extract(recovered)
        if base_names is None:
            base_names = list(result.prior_names)
        mapping = {name: idx for idx, name in enumerate(result.prior_names)}
        aligned_values = np.zeros(len(base_names), dtype=np.float32)
        aligned_masks = np.zeros(len(base_names), dtype=np.float32)
        for out_idx, name in enumerate(base_names):
            src_idx = mapping.get(name)
            if src_idx is None:
                continue
            aligned_values[out_idx] = float(result.prior_value[src_idx])
            aligned_masks[out_idx] = float(result.prior_mask[src_idx])
        value_rows.append(aligned_values)
        mask_rows.append(aligned_masks)
    if base_names is None:
        raise RuntimeError("Failed to infer prior-v2 feature schema from batch.")
    values = torch.from_numpy(np.stack(value_rows, axis=0)).to(
        device=x_10s.device, dtype=torch.float32
    )
    masks = torch.from_numpy(np.stack(mask_rows, axis=0)).to(
        device=x_10s.device, dtype=torch.float32
    )
    masked_values = values * masks
    return (masked_values, masks, base_names)


def _recover_signal_for_prior_v2(sample: np.ndarray, *, num_leads: int) -> np.ndarray:
    sample = np.asarray(sample, dtype=np.float32)
    if sample.ndim != 2:
        raise ValueError(
            f"Expected per-sample ECG with 2 dimensions, got shape {tuple(sample.shape)}"
        )
    if sample.shape[0] == num_leads or sample.shape[1] == num_leads:
        return sample
    if sample.shape[0] >= 1 and sample.shape[1] % num_leads == 0:
        crop_len = sample.shape[1] // num_leads
        crops = sample.reshape(sample.shape[0], crop_len, num_leads).transpose(0, 2, 1)
        return np.concatenate(list(crops), axis=1)
    if sample.shape[1] >= 1 and sample.shape[0] % num_leads == 0:
        crop_len = sample.shape[0] // num_leads
        crops = sample.T.reshape(sample.shape[1], crop_len, num_leads).transpose(0, 2, 1)
        return np.concatenate(list(crops), axis=1)
    raise ValueError(
        f"Cannot recover prior-v2 ECG layout for expected {num_leads} leads from shape {tuple(sample.shape)}"
    )


class FixedECGScatteringDescriptor(nn.Module):
    """Dependency-free, fixed multiscale wavelet-modulus descriptor for 12-lead ECG."""

    def __init__(
        self,
        *,
        num_leads: int = 12,
        kernel_sizes: tuple[int, ...] = (7, 15, 31, 63),
        temporal_bins: int = 4,
    ) -> None:
        super().__init__()
        self.num_leads = int(num_leads)
        self.kernel_sizes = tuple((int(size) for size in kernel_sizes))
        self.temporal_bins = int(temporal_bins)
        for index, size in enumerate(self.kernel_sizes):
            if size < 3 or size % 2 == 0:
                raise ValueError(f"Wavelet kernel size must be odd and >=3, got {size}")
            half = size // 2
            kernel = torch.zeros(size, dtype=torch.float32)
            kernel[:half] = 1.0 / float(half)
            kernel[half + 1 :] = -1.0 / float(half)
            kernel = kernel / kernel.square().sum().sqrt().clamp_min(1e-12)
            self.register_buffer(f"wavelet_{index}", kernel.view(1, 1, -1))
        self.output_dim = self.num_leads * len(self.kernel_sizes) * (self.temporal_bins + 2)

    def forward(self, flat_ecg: torch.Tensor) -> torch.Tensor:
        if flat_ecg.dim() != 2 or flat_ecg.shape[1] % self.num_leads != 0:
            raise ValueError(
                f"Expected flattened ECG (B,time*{self.num_leads}), got {tuple(flat_ecg.shape)}"
            )
        batch = int(flat_ecg.shape[0])
        time_steps = int(flat_ecg.shape[1] // self.num_leads)
        signal = flat_ecg.reshape(batch, time_steps, self.num_leads).transpose(1, 2)
        signal = signal - signal.mean(dim=-1, keepdim=True)
        signal = signal / signal.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-05)
        channels = signal.reshape(batch * self.num_leads, 1, time_steps)
        descriptors = []
        for index, size in enumerate(self.kernel_sizes):
            kernel = getattr(self, f"wavelet_{index}").to(
                device=channels.device, dtype=channels.dtype
            )
            modulus = F.conv1d(channels, kernel, padding=size // 2).abs()
            local = F.adaptive_avg_pool1d(modulus, self.temporal_bins).squeeze(1)
            mean = modulus.mean(dim=-1)
            std = modulus.std(dim=-1, unbiased=False)
            scale_features = torch.cat([local, mean, std], dim=1)
            descriptors.append(scale_features.reshape(batch, self.num_leads, -1))
        return torch.cat(descriptors, dim=2).reshape(batch, -1)


class MorphologyDescriptorRandomProjection(nn.Module):
    """Full lead-wise morphology descriptor projected into the stable feature space."""

    def __init__(self, out_dim: int, num_leads: int = 12, crop_len: int = 500, beta: float = 0.3):
        super().__init__()
        self.out_dim = int(out_dim)
        self.num_leads = int(num_leads)
        self.crop_len = int(crop_len)
        self.beta = float(beta)
        self.desc_dim = self.num_leads * 5
        self.W_morph = nn.Parameter(torch.randn(self.desc_dim, self.out_dim), requires_grad=False)
        nn.init.kaiming_uniform_(self.W_morph, a=math.sqrt(5))
        logger.info(
            "Morphology projection initialized | descriptor_dim=%d | out_dim=%d | beta=%.4f",
            self.desc_dim,
            self.out_dim,
            self.beta,
        )

    def get_descriptor_dim(self) -> int:
        return self.desc_dim

    def _prepare_signal(self, raw_x: torch.Tensor) -> Optional[torch.Tensor]:
        if raw_x.dim() == 4:
            raw_x = raw_x[:, 0]
        if raw_x.dim() == 2:
            batch, length = raw_x.shape
            expected = self.crop_len * self.num_leads
            if length == expected:
                return raw_x.view(batch, self.crop_len, self.num_leads).transpose(1, 2)
            if length % self.num_leads == 0:
                inferred_len = length // self.num_leads
                return raw_x.view(batch, inferred_len, self.num_leads).transpose(1, 2)
            return None
        if raw_x.dim() != 3:
            return None
        if raw_x.shape[1] == self.num_leads:
            return raw_x
        if raw_x.shape[2] == self.num_leads:
            return raw_x.transpose(1, 2)
        return None

    def _descriptor(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=2)
        std = x.std(dim=2, unbiased=False)
        peak_to_peak = x.max(dim=2).values - x.min(dim=2).values
        rms = torch.sqrt((x * x).mean(dim=2).clamp_min(1e-12))
        if x.size(2) > 1:
            mean_abs_diff = torch.abs(x[:, :, 1:] - x[:, :, :-1]).mean(dim=2)
        else:
            mean_abs_diff = torch.zeros_like(mean)
        desc = torch.cat([mean, std, peak_to_peak, rms, mean_abs_diff], dim=1)
        desc = torch.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
        desc = desc - desc.mean(dim=1, keepdim=True)
        desc = desc / desc.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-06)
        return desc

    def forward(self, raw_x: torch.Tensor) -> torch.Tensor:
        x = self._prepare_signal(raw_x)
        if x is None:
            return raw_x.new_zeros(raw_x.size(0), self.out_dim)
        desc = self._descriptor(x)
        return desc @ self.W_morph.to(device=desc.device, dtype=desc.dtype)


class SignedDualRandomProjection(nn.Module):
    """Shared signed-dual random projection with additive morphology prior."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        morph_beta: float = 0.3,
        num_leads: int = 12,
        crop_len: int = 500,
        use_bipolar_projection: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.use_bipolar_projection = bool(use_bipolar_projection)
        self.base_dim = (self.out_dim + 1) // 2 if self.use_bipolar_projection else self.out_dim
        self.W_rand = nn.Parameter(torch.randn(self.in_dim, self.base_dim), requires_grad=False)
        nn.init.kaiming_uniform_(self.W_rand, a=math.sqrt(5))
        self.morph_projection = MorphologyDescriptorRandomProjection(
            out_dim=self.out_dim, num_leads=num_leads, crop_len=crop_len, beta=morph_beta
        )
        logger.info(
            "Signed-dual projection initialized | in=%d | out=%d | bipolar=%s",
            self.in_dim,
            self.out_dim,
            self.use_bipolar_projection,
        )

    def forward(self, features: torch.Tensor, raw_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        projected = features @ self.W_rand.to(device=features.device, dtype=features.dtype)
        if self.use_bipolar_projection:
            base = torch.cat([F.relu(projected), F.relu(-projected)], dim=1)[:, : self.out_dim]
        else:
            base = F.relu(projected)
        if (
            raw_x is not None
            and self.morph_projection.beta > 0
            and (self.morph_projection.desc_dim > 0)
        ):
            base = base + self.morph_projection.beta * self.morph_projection(raw_x)
        return base


def _fixed_projection(in_dim: int, out_dim: int) -> nn.Linear:
    layer = nn.Linear(int(in_dim), int(out_dim), bias=False)
    nn.init.normal_(layer.weight, mean=0.0, std=float(in_dim) ** (-0.5))
    for parameter in layer.parameters():
        parameter.requires_grad = False
    return layer
