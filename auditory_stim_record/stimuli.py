"""Auditory stimulus generation for neurophysiology experiments."""

import numpy as np
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class StimulusParams:
    """Parameters for a single auditory stimulus."""
    type: Literal["tone", "noise", "chirp", "silence"] = "tone"
    frequency: float = 4000.0       # Hz (for tone/chirp start)
    frequency_end: float = 16000.0  # Hz (chirp end frequency)
    level: float = 70.0             # dB SPL
    duration: float = 0.05          # seconds (stim on-time)
    rise_fall: float = 0.005        # seconds (cosine-squared ramp)
    pre_stim: float = 0.1           # seconds of silence before stim
    post_stim: float = 0.2          # seconds of silence after stim
    sample_rate: int = 192000       # Hz (soundcard sample rate)
    # Calibration: dB SPL produced by full-scale (1.0) output
    calibration_db: float = 94.0


def _cosine_ramp(n_samples: int, n_ramp: int) -> np.ndarray:
    """Apply cosine-squared onset/offset ramp to a signal envelope."""
    env = np.ones(n_samples)
    ramp = np.sin(np.linspace(0, np.pi / 2, n_ramp)) ** 2
    env[:n_ramp] = ramp
    env[-n_ramp:] = ramp[::-1]
    return env


def _level_to_amplitude(level_db: float, calibration_db: float) -> float:
    """Convert dB SPL to digital amplitude given a calibration reference."""
    return 10 ** ((level_db - calibration_db) / 20.0)


def generate_tone(p: StimulusParams) -> np.ndarray:
    sr = p.sample_rate
    n_stim = int(p.duration * sr)
    n_ramp = int(p.rise_fall * sr)
    t = np.arange(n_stim) / sr
    signal = np.sin(2 * np.pi * p.frequency * t)
    signal *= _cosine_ramp(n_stim, n_ramp)
    return signal


def generate_noise(p: StimulusParams, seed: int | None = None) -> np.ndarray:
    """Gaussian white noise, bandlimited to [frequency, frequency_end] Hz."""
    from scipy.signal import butter, sosfilt

    sr = p.sample_rate
    n_stim = int(p.duration * sr)
    n_ramp = int(p.rise_fall * sr)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n_stim)

    low = p.frequency
    high = p.frequency_end
    nyq = sr / 2.0
    if low > 0 and high < nyq:
        sos = butter(4, [low / nyq, high / nyq], btype="band", output="sos")
        noise = sosfilt(sos, noise)
    elif low > 0:
        sos = butter(4, low / nyq, btype="high", output="sos")
        noise = sosfilt(sos, noise)

    rms = np.sqrt(np.mean(noise ** 2))
    if rms > 0:
        noise /= rms  # normalize to unit RMS

    noise *= _cosine_ramp(n_stim, n_ramp)
    return noise


def generate_chirp(p: StimulusParams) -> np.ndarray:
    from scipy.signal import chirp as scipy_chirp

    sr = p.sample_rate
    n_stim = int(p.duration * sr)
    n_ramp = int(p.rise_fall * sr)
    t = np.arange(n_stim) / sr
    signal = scipy_chirp(t, f0=p.frequency, f1=p.frequency_end, t1=p.duration,
                         method="logarithmic")
    signal *= _cosine_ramp(n_stim, n_ramp)
    return signal


def build_trial_waveform(p: StimulusParams, seed: int | None = None) -> np.ndarray:
    """Return a full trial waveform: [pre_stim silence | stimulus | post_stim silence]."""
    sr = p.sample_rate
    n_pre = int(p.pre_stim * sr)
    n_post = int(p.post_stim * sr)

    if p.type == "tone":
        stim = generate_tone(p)
    elif p.type == "noise":
        stim = generate_noise(p, seed=seed)
    elif p.type == "chirp":
        stim = generate_chirp(p)
    elif p.type == "silence":
        stim = np.zeros(int(p.duration * sr))
    else:
        raise ValueError(f"Unknown stimulus type: {p.type!r}")

    amplitude = _level_to_amplitude(p.level, p.calibration_db)
    stim *= amplitude
    stim = np.clip(stim, -1.0, 1.0)

    return np.concatenate([np.zeros(n_pre), stim, np.zeros(n_post)])


def make_frequency_sweep(
    frequencies: list[float],
    p: StimulusParams,
    randomize: bool = True,
    n_repeats: int = 10,
    rng: np.random.Generator | None = None,
) -> list[StimulusParams]:
    """Return a list of StimulusParams for a frequency-level sweep."""
    rng = rng or np.random.default_rng()
    trials = []
    for _ in range(n_repeats):
        for freq in frequencies:
            tp = StimulusParams(**p.__dict__)
            tp.frequency = freq
            trials.append(tp)
    if randomize:
        indices = rng.permutation(len(trials))
        trials = [trials[i] for i in indices]
    return trials


def make_level_sweep(
    levels: list[float],
    p: StimulusParams,
    randomize: bool = True,
    n_repeats: int = 10,
    rng: np.random.Generator | None = None,
) -> list[StimulusParams]:
    """Return a list of StimulusParams for a level sweep at fixed frequency."""
    rng = rng or np.random.default_rng()
    trials = []
    for _ in range(n_repeats):
        for lvl in levels:
            tp = StimulusParams(**p.__dict__)
            tp.level = lvl
            trials.append(tp)
    if randomize:
        indices = rng.permutation(len(trials))
        trials = [trials[i] for i in indices]
    return trials
