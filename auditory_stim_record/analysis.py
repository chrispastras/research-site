"""
Basic analysis utilities: PSTH, tuning curves, spike detection.
Intended for quick online and offline inspection of recorded data.
"""

import numpy as np
from pathlib import Path
from .data_handler import load_trial, list_trials
from .stimuli import StimulusParams


# ------------------------------------------------------------------
# Spike detection (threshold crossing)
# ------------------------------------------------------------------

def detect_spikes(
    trace: np.ndarray,
    sample_rate: int,
    threshold_sd: float = 4.0,
    dead_time_ms: float = 1.0,
    invert: bool = True,
) -> np.ndarray:
    """
    Detect threshold-crossing events (spikes) in a single-channel voltage trace.

    Parameters
    ----------
    trace : 1-D array of raw voltages (volts)
    sample_rate : int
    threshold_sd : float
        Spike detection threshold in units of signal SD (negative crossings).
    dead_time_ms : float
        Refractory period in ms – spikes closer together are suppressed.
    invert : bool
        Invert the signal before thresholding (for negative-going spikes).

    Returns
    -------
    spike_times : 1-D array of spike times in seconds.
    """
    sig = -trace if invert else trace
    sd = np.std(sig)
    thresh = threshold_sd * sd
    dead = int(dead_time_ms * 1e-3 * sample_rate)

    crossings = np.where((sig[:-1] < thresh) & (sig[1:] >= thresh))[0]
    if len(crossings) == 0:
        return np.array([])

    # Enforce refractory period
    kept = [crossings[0]]
    for c in crossings[1:]:
        if c - kept[-1] >= dead:
            kept.append(c)

    return np.array(kept) / sample_rate


# ------------------------------------------------------------------
# PSTH
# ------------------------------------------------------------------

def compute_psth(
    spike_times_list: list[np.ndarray],
    stim_onset: float,
    window: tuple[float, float] = (-0.05, 0.15),
    bin_size: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Peri-stimulus time histogram.

    Parameters
    ----------
    spike_times_list : list of 1-D arrays, each absolute spike times for one trial.
    stim_onset : float
        Stimulus onset time (seconds) within the trial.
    window : (pre, post) in seconds relative to stim onset.
    bin_size : float, seconds.

    Returns
    -------
    bin_centres : 1-D array of time bin centres (s, relative to stim onset)
    rate : 1-D array of mean firing rate (Hz) per bin
    """
    edges = np.arange(window[0], window[1] + bin_size, bin_size)
    counts = np.zeros(len(edges) - 1, dtype=float)
    n_trials = len(spike_times_list)

    for spk in spike_times_list:
        relative = spk - stim_onset
        within = relative[(relative >= window[0]) & (relative < window[1])]
        counts += np.histogram(within, bins=edges)[0]

    rate = counts / (n_trials * bin_size)
    centres = (edges[:-1] + edges[1:]) / 2
    return centres, rate


# ------------------------------------------------------------------
# Frequency tuning curve
# ------------------------------------------------------------------

def tuning_curve_from_file(
    path: str | Path,
    channel_idx: int = 0,
    response_window: tuple[float, float] = (0.0, 0.05),
    baseline_window: tuple[float, float] = (-0.05, 0.0),
    threshold_sd: float = 4.0,
) -> dict:
    """
    Compute a frequency tuning curve from an HDF5 file.

    Returns a dict mapping frequency → mean evoked spike count (net of baseline).
    """
    trial_list = list_trials(path)
    sr = trial_list[0]["daq_sample_rate"] or 30000

    freq_spikes: dict[float, list[float]] = {}

    for meta in trial_list:
        stim = StimulusParams(**meta["stim"])
        data, _, _ = load_trial(path, meta["trial_index"])
        trace = data[channel_idx]
        spikes = detect_spikes(trace, sr, threshold_sd=threshold_sd)

        onset = stim.pre_stim
        resp = np.sum((spikes >= onset + response_window[0]) &
                      (spikes < onset + response_window[1]))
        base = np.sum((spikes >= onset + baseline_window[0]) &
                      (spikes < onset + baseline_window[1]))
        net = resp - base

        freq_spikes.setdefault(stim.frequency, []).append(net)

    return {f: float(np.mean(v)) for f, v in sorted(freq_spikes.items())}
