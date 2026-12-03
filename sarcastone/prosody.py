"""Acoustic & prosodic DSP feature extractor using NumPy and SciPy.

Extracts pitch (F0), energy/intensity, speaking rate, pauses, stress irregularity,
vocal tension (jitter, shimmer, spectral tilt), spectral descriptors, and MFCCs,
plus smooth time-series contours for the interactive studio canvas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from scipy.fft import dct
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, lfilter, resample_poly

from sarcastone.config import (
    SAMPLE_RATE,
    FRAME_LENGTH_MS,
    HOP_LENGTH_MS,
    MIN_F0_HZ,
    MAX_F0_HZ,
    N_MFCC,
)


PROSODY_FEATURE_NAMES: List[str] = [
    "f0_mean_hz",
    "f0_std_hz",
    "f0_range_hz",
    "f0_slope_hz_per_sec",
    "f0_final_delta_hz",
    "jitter_local",
    "energy_mean_db",
    "energy_std_db",
    "energy_range_db",
    "energy_peak_ratio",
    "shimmer_local",
    "speaking_rate_sps",
    "articulation_rate_sps",
    "pause_count",
    "pause_ratio",
    "mean_pause_sec",
    "syllable_duration_cv",
    "voiced_fraction",
    "spectral_centroid_hz",
    "spectral_rolloff_hz",
    "spectral_tilt_db",
    "zcr_mean",
] + [f"mfcc_{i+1}_mean" for i in range(N_MFCC)] + [f"mfcc_{i+1}_std" for i in range(N_MFCC)]


@dataclass
class ProsodyAnalysis:
    features: Dict[str, float]
    feature_vector: np.ndarray
    duration_sec: float
    sample_rate: int
    # Derived perceptual summary scores for UI & mismatch layer
    vocal_valence: float      # [-1, +1] warm/buoyant (+) vs tense/weary (-)
    vocal_arousal: float      # [-1, +1] energetic/lively (+) vs subdued/deadpan (-)
    vocal_tension: float      # [0, 1] pressed/jittery/tense vocal effort
    # Contours for UI visualization
    times_sec: List[float]
    waveform_envelope: List[float]
    f0_contour_hz: List[Optional[float]]
    energy_contour_db: List[float]
    pause_regions: List[Tuple[float, float]]
    stress_peaks_sec: List[float]


def _resample_if_needed(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(audio.astype(np.float64), up, down).astype(np.float32)


def _mel_filterbank(n_fft: int, sr: int, n_mels: int = 26) -> np.ndarray:
    low_mel = 2595.0 * np.log10(1.0 + 50.0 / 700.0)
    high_mel = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        f_center = max(f_center, f_left + 1)
        f_right = max(f_right, f_center + 1)
        for k in range(f_left, min(f_center, fbank.shape[1])):
            fbank[m - 1, k] = (k - f_left) / (f_center - f_left)
        for k in range(f_center, min(f_right, fbank.shape[1])):
            fbank[m - 1, k] = (f_right - k) / (f_right - f_center)
    return fbank


def _estimate_f0_autocorr(frame: np.ndarray, sr: int, min_hz: float, max_hz: float) -> Optional[float]:
    energy = float(np.mean(frame ** 2))
    if energy < 1e-6:
        return None
    centered = frame - np.mean(frame)
    norm_denom = float(np.sum(centered ** 2))
    if norm_denom < 1e-8:
        return None

    acf = np.correlate(centered, centered, mode="full")[len(centered) - 1 :] / norm_denom
    min_lag = max(1, int(sr / max_hz))
    max_lag = min(len(acf) - 1, int(sr / min_hz))
    if max_lag <= min_lag + 2:
        return None

    segment = acf[min_lag:max_lag]
    peak_idx = int(np.argmax(segment))
    peak_val = float(segment[peak_idx])
    if peak_val < 0.32:
        return None

    lag = min_lag + peak_idx
    # Parabolic interpolation for sub-sample F0 accuracy
    if 0 < peak_idx < len(segment) - 1:
        y0, y1, y2 = segment[peak_idx - 1], segment[peak_idx], segment[peak_idx + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            lag += 0.5 * (y0 - y2) / denom

    f0 = sr / max(lag, 1e-6)
    if min_hz <= f0 <= max_hz:
        return float(f0)
    return None


def extract_prosody(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> ProsodyAnalysis:
    """Compute full prosodic feature vector and visualizable time-series contours."""
    sig = _resample_if_needed(np.asarray(audio, dtype=np.float32), sample_rate, SAMPLE_RATE)
    sr = SAMPLE_RATE

    # Ensure minimum length (0.25s) and DC removal
    if len(sig) < int(0.25 * sr):
        sig = np.pad(sig, (0, int(0.25 * sr) - len(sig)))
    sig = sig - np.mean(sig)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = sig / peak * 0.90

    duration_sec = float(len(sig) / sr)
    frame_len = int(FRAME_LENGTH_MS * sr / 1000.0)
    hop_len = int(HOP_LENGTH_MS * sr / 1000.0)
    n_fft = 512

    # Frame signal
    n_frames = max(1, 1 + (len(sig) - frame_len) // hop_len)
    win = np.hanning(frame_len)
    frames = np.zeros((n_frames, frame_len), dtype=np.float64)
    for i in range(n_frames):
        start = i * hop_len
        chunk = sig[start : start + frame_len]
        if len(chunk) < frame_len:
            chunk = np.pad(chunk, (0, frame_len - len(chunk)))
        frames[i] = chunk

    frame_times = (np.arange(n_frames) * hop_len + frame_len / 2.0) / sr

    # RMS Energy (dB) and Zero Crossing Rate
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    energy_db = 20.0 * np.log10(rms + 1e-6)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)

    # Active speech mask & pause detection
    noise_floor_db = float(np.percentile(energy_db, 15))
    speech_thresh_db = max(noise_floor_db + 8.0, float(np.max(energy_db)) - 26.0)
    active_mask = energy_db > speech_thresh_db

    # Trim leading/trailing silence for internal pause metrics
    active_indices = np.where(active_mask)[0]
    if len(active_indices) >= 2:
        first_act, last_act = int(active_indices[0]), int(active_indices[-1])
    else:
        first_act, last_act = 0, n_frames - 1

    internal_mask = active_mask[first_act : last_act + 1]
    pause_mask = ~internal_mask
    pause_ratio = float(np.mean(pause_mask)) if len(internal_mask) > 0 else 0.0

    # Contiguous internal pause regions >= 60ms
    pause_regions: List[Tuple[float, float]] = []
    min_pause_frames = max(4, int(0.06 / (HOP_LENGTH_MS / 1000.0)))
    in_pause = False
    p_start = 0
    for idx in range(first_act, last_act + 1):
        if not active_mask[idx] and not in_pause:
            in_pause = True
            p_start = idx
        elif active_mask[idx] and in_pause:
            in_pause = False
            if (idx - p_start) >= min_pause_frames:
                pause_regions.append((round(float(frame_times[p_start]), 3), round(float(frame_times[idx - 1]), 3)))
    if in_pause and (last_act - p_start) >= min_pause_frames:
        pause_regions.append((round(float(frame_times[p_start]), 3), round(float(frame_times[last_act]), 3)))

    pause_count = float(len(pause_regions))
    mean_pause_sec = (
        float(np.mean([e - s for s, e in pause_regions])) if pause_regions else 0.0
    )

    # Pitch (F0) contour
    f0_raw = np.array(
        [
            _estimate_f0_autocorr(frames[i], sr, MIN_F0_HZ, MAX_F0_HZ) if active_mask[i] else np.nan
            for i in range(n_frames)
        ],
        dtype=np.float64,
    )
    voiced_idx = np.where(~np.isnan(f0_raw))[0]
    voiced_fraction = float(len(voiced_idx) / max(1, n_frames))

    if len(voiced_idx) >= 3:
        f0_voiced = median_filter(f0_raw[voiced_idx], size=min(5, len(voiced_idx)))
        f0_smooth = np.full_like(f0_raw, np.nan)
        f0_smooth[voiced_idx] = f0_voiced

        f0_mean = float(np.mean(f0_voiced))
        f0_std = float(np.std(f0_voiced))
        f0_range = float(np.percentile(f0_voiced, 95) - np.percentile(f0_voiced, 5))

        # Linear slope across voiced frames
        t_v = frame_times[voiced_idx]
        if len(t_v) >= 2 and (t_v[-1] - t_v[0]) > 1e-4:
            slope, _ = np.polyfit(t_v - t_v[0], f0_voiced, 1)
            f0_slope = float(slope)
        else:
            f0_slope = 0.0

        # Final 25% vs middle 50% F0 shift
        q1 = max(1, len(f0_voiced) // 4)
        q3 = max(q1 + 1, (3 * len(f0_voiced)) // 4)
        mid_mean = float(np.mean(f0_voiced[q1:q3]))
        end_mean = float(np.mean(f0_voiced[q3:])) if q3 < len(f0_voiced) else float(f0_voiced[-1])
        f0_final_delta = end_mean - mid_mean

        # Local jitter (relative adjacent period difference)
        periods = 1.0 / np.maximum(f0_raw[voiced_idx], MIN_F0_HZ)
        if len(periods) > 2:
            jitter_local = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-9))
        else:
            jitter_local = 0.0
    else:
        f0_smooth = f0_raw
        f0_mean, f0_std, f0_range, f0_slope, f0_final_delta, jitter_local = 145.0, 12.0, 25.0, 0.0, 0.0, 0.01

    # Energy metrics & Shimmer
    active_rms = rms[active_indices] if len(active_indices) > 0 else rms
    active_edb = energy_db[active_indices] if len(active_indices) > 0 else energy_db
    energy_mean_db = float(np.mean(active_edb))
    energy_std_db = float(np.std(active_edb))
    energy_range_db = float(np.percentile(active_edb, 95) - np.percentile(active_edb, 5))
    energy_peak_ratio = float(np.max(active_rms) / (np.mean(active_rms) + 1e-9))
    if len(active_rms) > 2:
        shimmer_local = float(np.mean(np.abs(np.diff(active_rms))) / (np.mean(active_rms) + 1e-9))
    else:
        shimmer_local = 0.03

    # Speaking rate & syllable-nucleus stress peaks
    # Smooth normalized RMS envelope for syllable-like peaks
    kernel_len = max(3, int(0.05 / (HOP_LENGTH_MS / 1000.0)))
    smooth_rms = np.convolve(rms, np.ones(kernel_len) / kernel_len, mode="same")
    min_peak_dist = max(4, int(0.11 / (HOP_LENGTH_MS / 1000.0)))
    prominence = max(0.04 * float(np.max(smooth_rms)), 1e-4)
    peaks, _ = find_peaks(smooth_rms, distance=min_peak_dist, prominence=prominence)
    stress_peaks_sec = [round(float(frame_times[p]), 3) for p in peaks if active_mask[p]]
    n_syl_peaks = max(1, len(stress_peaks_sec))

    active_dur_sec = max(0.25, float(len(active_indices) * (HOP_LENGTH_MS / 1000.0)))
    speaking_rate_sps = float(n_syl_peaks / max(0.25, duration_sec))
    articulation_rate_sps = float(n_syl_peaks / active_dur_sec)

    if len(stress_peaks_sec) >= 3:
        ioi = np.diff(stress_peaks_sec)
        syllable_duration_cv = float(np.std(ioi) / (np.mean(ioi) + 1e-6))
    else:
        syllable_duration_cv = 0.20

    # Spectral & MFCC analysis
    windowed = frames * win[None, :]
    spec = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1))
    power_spec = (spec ** 2) / n_fft
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    active_spec = spec[active_indices] if len(active_indices) > 0 else spec
    active_power = power_spec[active_indices] if len(active_indices) > 0 else power_spec

    mag_sum = np.sum(active_spec, axis=1, keepdims=True) + 1e-9
    centroid = np.sum(active_spec * freqs[None, :], axis=1) / mag_sum[:, 0]
    spectral_centroid_hz = float(np.mean(centroid))

    cum_energy = np.cumsum(active_power, axis=1)
    total_energy = cum_energy[:, -1:] + 1e-9
    rolloff_idx = np.argmax(cum_energy >= 0.85 * total_energy, axis=1)
    spectral_rolloff_hz = float(np.mean(freqs[rolloff_idx]))

    # Spectral tilt: ratio of low-band (100-1000 Hz) to high-band (1000-4000 Hz) energy in dB
    low_band = (freqs >= 100.0) & (freqs < 1000.0)
    high_band = (freqs >= 1000.0) & (freqs <= 4000.0)
    low_e = np.mean(active_power[:, low_band], axis=1) + 1e-10
    high_e = np.mean(active_power[:, high_band], axis=1) + 1e-10
    spectral_tilt_db = float(np.mean(10.0 * np.log10(low_e / high_e)))

    # MFCCs
    fbank = _mel_filterbank(n_fft, sr, n_mels=26)
    mel_energy = np.dot(active_power, fbank.T) + 1e-9
    log_mel = np.log(mel_energy)
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    mfcc_means = np.mean(mfccs, axis=0)
    mfcc_stds = np.std(mfccs, axis=0)

    feat_dict: Dict[str, float] = {
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
        "f0_range_hz": f0_range,
        "f0_slope_hz_per_sec": f0_slope,
        "f0_final_delta_hz": f0_final_delta,
        "jitter_local": jitter_local,
        "energy_mean_db": energy_mean_db,
        "energy_std_db": energy_std_db,
        "energy_range_db": energy_range_db,
        "energy_peak_ratio": energy_peak_ratio,
        "shimmer_local": shimmer_local,
        "speaking_rate_sps": speaking_rate_sps,
        "articulation_rate_sps": articulation_rate_sps,
        "pause_count": pause_count,
        "pause_ratio": pause_ratio,
        "mean_pause_sec": mean_pause_sec,
        "syllable_duration_cv": syllable_duration_cv,
        "voiced_fraction": voiced_fraction,
        "spectral_centroid_hz": spectral_centroid_hz,
        "spectral_rolloff_hz": spectral_rolloff_hz,
        "spectral_tilt_db": spectral_tilt_db,
        "zcr_mean": float(np.mean(zcr[active_indices] if len(active_indices) > 0 else zcr)),
    }
    for i in range(N_MFCC):
        feat_dict[f"mfcc_{i+1}_mean"] = float(mfcc_means[i])
    for i in range(N_MFCC):
        feat_dict[f"mfcc_{i+1}_std"] = float(mfcc_stds[i])

    feature_vector = np.array([feat_dict[k] for k in PROSODY_FEATURE_NAMES], dtype=np.float32)
    feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

    # Heuristic perceptual summary scores (used as interpretable auxiliary coordinates alongside learned NN)
    pitch_z = (f0_mean - 155.0) / 35.0
    slope_z = f0_slope / 18.0
    rate_z = (speaking_rate_sps - 4.0) / 1.1
    tension_raw = (
        0.35 * np.clip(jitter_local / 0.015, 0.0, 1.5)
        + 0.30 * np.clip(shimmer_local / 0.08, 0.0, 1.5)
        + 0.20 * np.clip(pause_ratio / 0.35, 0.0, 1.5)
        + 0.15 * np.clip((spectral_tilt_db - 6.0) / 10.0, 0.0, 1.5)
    )
    vocal_tension = float(np.clip(tension_raw, 0.0, 1.0))
    vocal_valence = float(np.tanh(0.45 * pitch_z + 0.35 * slope_z + 0.30 * rate_z - 0.90 * (vocal_tension - 0.38)))
    vocal_arousal = float(np.tanh(0.40 * (f0_std / 20.0 - 0.7) + 0.35 * rate_z + 0.25 * (energy_range_db / 16.0 - 0.8)))

    # Downsampled contours for smooth studio canvas rendering (~90 points)
    n_pts = min(96, n_frames)
    sample_idx = np.linspace(0, n_frames - 1, n_pts).astype(int)
    times_out = [round(float(frame_times[i]), 3) for i in sample_idx]
    wave_norm = rms / (float(np.max(rms)) + 1e-8)
    wave_out = [round(float(wave_norm[i]), 4) for i in sample_idx]
    f0_out = [None if np.isnan(f0_smooth[i]) else round(float(f0_smooth[i]), 1) for i in sample_idx]
    edb_out = [round(float(energy_db[i]), 2) for i in sample_idx]

    return ProsodyAnalysis(
        features=feat_dict,
        feature_vector=feature_vector,
        duration_sec=round(duration_sec, 3),
        sample_rate=sr,
        vocal_valence=round(vocal_valence, 4),
        vocal_arousal=round(vocal_arousal, 4),
        vocal_tension=round(vocal_tension, 4),
        times_sec=times_out,
        waveform_envelope=wave_out,
        f0_contour_hz=f0_out,
        energy_contour_db=edb_out,
        pause_regions=pause_regions,
        stress_peaks_sec=stress_peaks_sec,
    )
