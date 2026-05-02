"""HDF5-based data storage for auditory neurophysiology experiments."""

import h5py
import numpy as np
import json
import time
import logging
from pathlib import Path
from dataclasses import asdict

from .stimuli import StimulusParams

log = logging.getLogger(__name__)


class DataWriter:
    """
    Writes trial data incrementally to an HDF5 file.

    File layout
    -----------
    /metadata            group   – experiment-level metadata (JSON attrs)
    /trials/trial_XXXXX  group   – one group per trial
        .attrs["stim"]   JSON    – StimulusParams dict
        .attrs["t_start"] float  – wall-clock time of trial start
        data             dataset – shape (n_channels, n_samples), float64
        channel_labels   dataset – UTF-8 strings

    Parameters
    ----------
    path : str | Path
        Output file path. Parent directory is created if needed.
    daq_sample_rate : int
        Recording sample rate in Hz (stored as metadata).
    """

    def __init__(self, path: str | Path, daq_sample_rate: int = 30000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.daq_sample_rate = daq_sample_rate
        self._trial_count = 0

        self._file = h5py.File(self.path, "w")
        self._file.attrs["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._file.attrs["daq_sample_rate"] = daq_sample_rate
        self._trials_grp = self._file.create_group("trials")
        log.info("Opened data file: %s", self.path)

    def write_trial(
        self,
        data: np.ndarray,
        stim_params: StimulusParams,
        channel_labels: list[str],
        t_start: float | None = None,
    ) -> str:
        """
        Write one trial to the HDF5 file.

        Parameters
        ----------
        data : np.ndarray, shape (n_channels, n_samples)
        stim_params : StimulusParams
        channel_labels : list[str]
        t_start : float | None
            Wall-clock time at trial start (time.time()). Defaults to now.

        Returns
        -------
        str : trial group name, e.g. "trial_00001"
        """
        name = f"trial_{self._trial_count:05d}"
        grp = self._trials_grp.create_group(name)
        grp.attrs["stim"] = json.dumps(asdict(stim_params))
        grp.attrs["t_start"] = t_start or time.time()
        grp.attrs["trial_index"] = self._trial_count

        grp.create_dataset("data", data=data, compression="gzip", compression_opts=4)
        dt = h5py.string_dtype(encoding="utf-8")
        grp.create_dataset("channel_labels", data=np.array(channel_labels, dtype=object),
                           dtype=dt)

        self._file.flush()
        self._trial_count += 1
        return name

    def write_metadata(self, metadata: dict) -> None:
        """Store arbitrary experiment metadata as JSON-serialisable attrs."""
        for k, v in metadata.items():
            self._file.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
        self._file.flush()

    @property
    def n_trials(self) -> int:
        return self._trial_count

    def close(self) -> None:
        if self._file.id.valid:
            self._file.attrs["n_trials"] = self._trial_count
            self._file.close()
            log.info("Closed data file: %s (%d trials)", self.path, self._trial_count)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ------------------------------------------------------------------
# Quick-look loader
# ------------------------------------------------------------------

def load_trial(path: str | Path, trial_index: int) -> tuple[np.ndarray, StimulusParams, list[str]]:
    """Load a single trial from an HDF5 file."""
    with h5py.File(path, "r") as f:
        name = f"trial_{trial_index:05d}"
        grp = f["trials"][name]
        data = grp["data"][:]
        stim = StimulusParams(**json.loads(grp.attrs["stim"]))
        labels = [s.decode() if isinstance(s, bytes) else s
                  for s in grp["channel_labels"][:]]
    return data, stim, labels


def list_trials(path: str | Path) -> list[dict]:
    """Return a list of trial metadata dicts from an HDF5 file."""
    trials = []
    with h5py.File(path, "r") as f:
        sr = f.attrs.get("daq_sample_rate", None)
        for name in sorted(f["trials"].keys()):
            grp = f["trials"][name]
            entry = {
                "name": name,
                "trial_index": int(grp.attrs.get("trial_index", -1)),
                "t_start": float(grp.attrs.get("t_start", 0)),
                "stim": json.loads(grp.attrs["stim"]),
                "shape": grp["data"].shape,
                "daq_sample_rate": sr,
            }
            trials.append(entry)
    return trials
