"""
Main experiment runner for auditory neurophysiology stim-and-record sessions.

Usage
-----
    python -m auditory_stim_record.stim_record --config config.yaml

Or import and call run_experiment() from your own script.
"""

import argparse
import logging
import time
import threading
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Callable

import numpy as np
import yaml

from .stimuli import StimulusParams, build_trial_waveform, make_frequency_sweep, make_level_sweep
from .data_handler import DataWriter

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Experiment configuration
# ------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    # --- Experiment identity ---
    subject_id: str = "subj01"
    session: str = "ses01"
    output_dir: str = "./data"

    # --- Soundcard ---
    audio_device: str | int = 0          # device index or substring of device name
    audio_sample_rate: int = 192000
    audio_channels: int = 1
    calibration_db: float = 94.0         # dB SPL at full-scale output

    # --- NI DAQ ---
    daq_device: str = "Dev1"
    daq_ai_channels: list = field(default_factory=lambda: ["ai0"])
    daq_sample_rate: int = 30000
    daq_terminal_config: str = "DIFF"    # RSE | NRSE | DIFF
    daq_voltage_range: list = field(default_factory=lambda: [-10.0, 10.0])
    daq_do_channel: str = "port0/line0"  # TTL sync output; set "" to disable
    ttl_duration_ms: float = 10.0        # TTL pulse duration in ms

    # --- Default stimulus ---
    stim_type: str = "tone"              # tone | noise | chirp | silence
    stim_frequency: float = 4000.0       # Hz
    stim_level: float = 70.0            # dB SPL
    stim_duration: float = 0.05          # s
    stim_rise_fall: float = 0.005        # s
    pre_stim: float = 0.1               # s
    post_stim: float = 0.2              # s

    # --- Sweep parameters ---
    sweep_type: str = "frequency"        # frequency | level | none
    sweep_frequencies: list = field(default_factory=lambda: [1000, 2000, 4000, 8000, 16000, 32000])
    sweep_levels: list = field(default_factory=lambda: [20, 40, 60, 80])
    n_repeats: int = 10
    randomize: bool = True

    # --- Inter-trial interval ---
    iti_mean: float = 0.5               # s (mean ITI; actual ITI is jittered)
    iti_jitter: float = 0.1             # s (uniform jitter ± iti_jitter)

    # --- Misc ---
    dry_run: bool = False               # if True, skip hardware; simulate timing only
    log_level: str = "INFO"


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path) as f:
        d = yaml.safe_load(f)
    return ExperimentConfig(**{k: v for k, v in d.items() if hasattr(ExperimentConfig, k)})


def _make_output_path(cfg: ExperimentConfig) -> Path:
    ts = time.strftime("%Y%m%dT%H%M%S")
    fname = f"{cfg.subject_id}_{cfg.session}_{ts}.h5"
    return Path(cfg.output_dir) / fname


# ------------------------------------------------------------------
# Trial sequence builder
# ------------------------------------------------------------------

def build_trial_sequence(cfg: ExperimentConfig) -> list[StimulusParams]:
    base = StimulusParams(
        type=cfg.stim_type,
        frequency=cfg.stim_frequency,
        level=cfg.stim_level,
        duration=cfg.stim_duration,
        rise_fall=cfg.stim_rise_fall,
        pre_stim=cfg.pre_stim,
        post_stim=cfg.post_stim,
        sample_rate=cfg.audio_sample_rate,
        calibration_db=cfg.calibration_db,
    )

    if cfg.sweep_type == "frequency":
        return make_frequency_sweep(
            cfg.sweep_frequencies, base,
            randomize=cfg.randomize, n_repeats=cfg.n_repeats,
        )
    elif cfg.sweep_type == "level":
        return make_level_sweep(
            cfg.sweep_levels, base,
            randomize=cfg.randomize, n_repeats=cfg.n_repeats,
        )
    else:
        return [base] * cfg.n_repeats


# ------------------------------------------------------------------
# Core experiment loop
# ------------------------------------------------------------------

def run_experiment(
    cfg: ExperimentConfig,
    progress_callback: Callable[[int, int, StimulusParams], None] | None = None,
) -> Path:
    """
    Run a full stim-and-record experiment.

    Parameters
    ----------
    cfg : ExperimentConfig
    progress_callback : callable(trial_idx, n_trials, stim_params) | None
        Called after each trial completes (useful for GUIs).

    Returns
    -------
    Path : path to the saved HDF5 data file.
    """
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    trials = build_trial_sequence(cfg)
    n_trials = len(trials)
    output_path = _make_output_path(cfg)

    log.info("Subject: %s | Session: %s | Trials: %d", cfg.subject_id, cfg.session, n_trials)
    log.info("Output: %s", output_path)

    if cfg.dry_run:
        log.info("DRY RUN — no hardware will be accessed.")
        _dry_run(trials, cfg, progress_callback)
        return output_path

    # Hardware imports are deferred so the module can be loaded without drivers.
    from .audio_interface import AudioPlayer
    from .daq_interface import DAQRecorder

    # --- Compute DAQ trial length to match audio trial length ---
    sample_p = trials[0]
    trial_duration = sample_p.pre_stim + sample_p.duration + sample_p.post_stim
    n_daq_samples = int(trial_duration * cfg.daq_sample_rate)
    ttl_onset = int(sample_p.pre_stim * cfg.daq_sample_rate)
    ttl_dur = int((cfg.ttl_duration_ms / 1000.0) * cfg.daq_sample_rate)

    audio = AudioPlayer(
        device=cfg.audio_device,
        sample_rate=cfg.audio_sample_rate,
        channels=cfg.audio_channels,
    )

    recorder = DAQRecorder(
        device=cfg.daq_device,
        ai_channels=cfg.daq_ai_channels,
        sample_rate=cfg.daq_sample_rate,
        n_samples=n_daq_samples,
        terminal_config=cfg.daq_terminal_config,
        voltage_range=(cfg.daq_voltage_range[0], cfg.daq_voltage_range[1]),
        do_channel=cfg.daq_do_channel or None,
        ttl_onset_sample=ttl_onset,
        ttl_duration_samples=ttl_dur,
    )

    rng = np.random.default_rng()

    with DataWriter(output_path, daq_sample_rate=cfg.daq_sample_rate) as writer:
        writer.write_metadata(asdict(cfg))

        for trial_idx, stim_params in enumerate(trials):
            # Recompute DAQ sizing if trial duration can change across trials
            # (e.g. if sweep changes duration; typically it doesn't)
            trial_dur = stim_params.pre_stim + stim_params.duration + stim_params.post_stim
            if int(trial_dur * cfg.daq_sample_rate) != n_daq_samples:
                n_daq_samples = int(trial_dur * cfg.daq_sample_rate)
                ttl_onset = int(stim_params.pre_stim * cfg.daq_sample_rate)
                recorder.n_samples = n_daq_samples
                recorder.ttl_onset_sample = ttl_onset

            waveform = build_trial_waveform(stim_params, seed=trial_idx)

            log.info(
                "Trial %d/%d  type=%s  freq=%.0f Hz  level=%.0f dB",
                trial_idx + 1, n_trials,
                stim_params.type, stim_params.frequency, stim_params.level,
            )

            t_start = time.time()

            # Launch DAQ acquisition and audio playback concurrently.
            # The DAQ starts immediately; audio begins simultaneously via a thread.
            # Hardware TTL (DO channel) is synchronised to the AI sample clock.
            daq_data: list[np.ndarray] = []
            daq_exc: list[Exception] = []

            def _daq_thread():
                try:
                    daq_data.append(recorder.acquire_trial())
                except Exception as e:
                    daq_exc.append(e)

            t = threading.Thread(target=_daq_thread, daemon=True)
            t.start()

            # Small sleep to let DAQ arm before audio starts
            time.sleep(0.002)
            audio.play(waveform)

            t.join(timeout=trial_dur + 5.0)
            if daq_exc:
                raise daq_exc[0]
            if not daq_data:
                raise RuntimeError(f"DAQ acquisition timed out on trial {trial_idx}")

            writer.write_trial(
                data=daq_data[0],
                stim_params=stim_params,
                channel_labels=recorder.channel_labels(),
                t_start=t_start,
            )

            if progress_callback:
                progress_callback(trial_idx, n_trials, stim_params)

            # Inter-trial interval
            iti = cfg.iti_mean + rng.uniform(-cfg.iti_jitter, cfg.iti_jitter)
            time.sleep(max(iti, 0.0))

    log.info("Experiment complete. %d trials saved to %s", n_trials, output_path)
    audio.close()
    return output_path


# ------------------------------------------------------------------
# Dry-run (no hardware)
# ------------------------------------------------------------------

def _dry_run(
    trials: list[StimulusParams],
    cfg: ExperimentConfig,
    callback: Callable | None,
) -> None:
    for i, p in enumerate(trials):
        dur = p.pre_stim + p.duration + p.post_stim
        log.info(
            "[DRY RUN] Trial %d/%d  type=%s  freq=%.0f Hz  level=%.0f dB  dur=%.3f s",
            i + 1, len(trials), p.type, p.frequency, p.level, dur,
        )
        time.sleep(dur * 0.05)  # simulate at 20x speed
        if callback:
            callback(i, len(trials), p)


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Auditory stim-and-record for neurophysiology.")
    p.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    p.add_argument("--subject", type=str, default=None, help="Override subject_id.")
    p.add_argument("--session", type=str, default=None, help="Override session label.")
    p.add_argument("--dry-run", action="store_true", help="Simulate without hardware.")
    p.add_argument("--list-audio", action="store_true", help="List audio devices and exit.")
    p.add_argument("--list-daq", action="store_true", help="List NI DAQ devices and exit.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.list_audio:
        from .audio_interface import list_devices as list_audio
        list_audio()
        return

    if args.list_daq:
        from .daq_interface import list_devices as list_daq
        for name in list_daq():
            print(name)
        return

    cfg = load_config(args.config) if args.config else ExperimentConfig()
    if args.subject:
        cfg.subject_id = args.subject
    if args.session:
        cfg.session = args.session
    if args.dry_run:
        cfg.dry_run = True

    run_experiment(cfg)


if __name__ == "__main__":
    main()
