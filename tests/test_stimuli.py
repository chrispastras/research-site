"""Tests for stimulus generation — no hardware required."""

import numpy as np
import pytest
from auditory_stim_record.stimuli import (
    StimulusParams,
    build_trial_waveform,
    make_frequency_sweep,
    make_level_sweep,
)


def _base(sr=44100) -> StimulusParams:
    return StimulusParams(
        type="tone",
        frequency=1000.0,
        level=70.0,
        duration=0.05,
        rise_fall=0.005,
        pre_stim=0.1,
        post_stim=0.1,
        sample_rate=sr,
        calibration_db=94.0,
    )


def test_tone_length():
    p = _base()
    wav = build_trial_waveform(p)
    expected = int((p.pre_stim + p.duration + p.post_stim) * p.sample_rate)
    assert len(wav) == expected


def test_tone_amplitude_bounded():
    p = _base()
    wav = build_trial_waveform(p)
    assert np.all(np.abs(wav) <= 1.0 + 1e-9)


def test_tone_pre_post_silence():
    p = _base()
    wav = build_trial_waveform(p)
    pre = wav[: int(p.pre_stim * p.sample_rate)]
    post = wav[-int(p.post_stim * p.sample_rate):]
    assert np.allclose(pre, 0.0)
    assert np.allclose(post, 0.0)


def test_noise_reproducible_with_seed():
    p = _base()
    p.type = "noise"
    w1 = build_trial_waveform(p, seed=42)
    w2 = build_trial_waveform(p, seed=42)
    assert np.array_equal(w1, w2)


def test_noise_different_seeds():
    p = _base()
    p.type = "noise"
    w1 = build_trial_waveform(p, seed=1)
    w2 = build_trial_waveform(p, seed=2)
    assert not np.array_equal(w1, w2)


def test_chirp_length():
    p = _base()
    p.type = "chirp"
    p.frequency = 1000.0
    p.frequency_end = 8000.0
    wav = build_trial_waveform(p)
    expected = int((p.pre_stim + p.duration + p.post_stim) * p.sample_rate)
    assert len(wav) == expected


def test_silence_all_zeros():
    p = _base()
    p.type = "silence"
    wav = build_trial_waveform(p)
    assert np.allclose(wav, 0.0)


def test_frequency_sweep_count():
    p = _base()
    freqs = [1000, 2000, 4000]
    n_rep = 5
    trials = make_frequency_sweep(freqs, p, randomize=False, n_repeats=n_rep)
    assert len(trials) == len(freqs) * n_rep


def test_frequency_sweep_covers_all_freqs():
    p = _base()
    freqs = [1000.0, 2000.0, 4000.0]
    trials = make_frequency_sweep(freqs, p, n_repeats=3)
    found = {t.frequency for t in trials}
    assert found == set(freqs)


def test_level_sweep_count():
    p = _base()
    levels = [40.0, 60.0, 80.0]
    trials = make_level_sweep(levels, p, randomize=False, n_repeats=4)
    assert len(trials) == len(levels) * 4


def test_level_above_calibration_clips():
    """A stimulus well above calibration_db should be clipped to ±1."""
    p = _base()
    p.level = p.calibration_db + 40  # vastly over full scale
    wav = build_trial_waveform(p)
    assert np.max(np.abs(wav)) <= 1.0 + 1e-9
