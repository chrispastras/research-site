"""Tests for HDF5 data writer/reader — no hardware required."""

import tempfile
import numpy as np
import pytest
from auditory_stim_record.data_handler import DataWriter, load_trial, list_trials
from auditory_stim_record.stimuli import StimulusParams



def _fake_stim():
    return StimulusParams(type="tone", frequency=4000.0, level=70.0,
                          duration=0.05, rise_fall=0.005,
                          pre_stim=0.1, post_stim=0.2,
                          sample_rate=44100, calibration_db=94.0)


def test_write_and_read_roundtrip():
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        path = f.name
        data = np.random.randn(2, 900)
        stim = _fake_stim()
        labels = ["Dev1/ai0", "Dev1/ai1"]

        with DataWriter(path, daq_sample_rate=30000) as w:
            name = w.write_trial(data, stim, labels)
            assert name == "trial_00000"
            assert w.n_trials == 1

        loaded_data, loaded_stim, loaded_labels = load_trial(path, 0)
        assert np.allclose(loaded_data, data)
        assert loaded_stim.frequency == stim.frequency
        assert loaded_labels == labels


def test_multiple_trials():
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        path = f.name
        stim = _fake_stim()
        with DataWriter(path) as w:
            for _ in range(5):
                w.write_trial(np.zeros((1, 100)), stim, ["ch0"])
            assert w.n_trials == 5

        meta = list_trials(path)
        assert len(meta) == 5
        assert [m["trial_index"] for m in meta] == list(range(5))


def test_metadata_stored():
    with tempfile.NamedTemporaryFile(suffix=".h5") as f:
        path = f.name
        with DataWriter(path) as w:
            w.write_metadata({"subject_id": "s01", "session": "ses01"})
            w.write_trial(np.zeros((1, 10)), _fake_stim(), ["ch0"])

        import h5py
        with h5py.File(path, "r") as hf:
            assert hf.attrs["subject_id"] == "s01"
