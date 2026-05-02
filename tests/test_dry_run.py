"""Integration test: dry-run experiment loop (no hardware)."""

import tempfile
from pathlib import Path
from auditory_stim_record.stim_record import ExperimentConfig, run_experiment


def test_dry_run_completes():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ExperimentConfig(
            subject_id="test",
            session="s00",
            output_dir=tmp,
            sweep_type="frequency",
            sweep_frequencies=[1000, 4000],
            n_repeats=2,
            randomize=False,
            dry_run=True,
            log_level="WARNING",
        )
        out = run_experiment(cfg)
        # In dry-run mode the file is not actually written, but the path is returned.
        assert isinstance(out, Path)


def test_dry_run_progress_callback():
    calls = []

    def cb(idx, total, params):
        calls.append((idx, total, params.frequency))

    with tempfile.TemporaryDirectory() as tmp:
        cfg = ExperimentConfig(
            subject_id="test",
            session="s00",
            output_dir=tmp,
            sweep_type="frequency",
            sweep_frequencies=[1000, 4000],
            n_repeats=1,
            randomize=False,
            dry_run=True,
            log_level="WARNING",
        )
        run_experiment(cfg, progress_callback=cb)

    assert len(calls) == 2
    assert all(total == 2 for _, total, _ in calls)
