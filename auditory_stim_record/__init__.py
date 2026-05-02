"""auditory_stim_record – stim and record for auditory neurophysiology."""

# Core stimulus generation — no hardware dependencies.
from .stimuli import StimulusParams, build_trial_waveform, make_frequency_sweep, make_level_sweep
from .data_handler import DataWriter, load_trial, list_trials

# Hardware interfaces — imported lazily to allow the package to load on
# machines without PortAudio or NI-DAQmx drivers (e.g. offline analysis).
def __getattr__(name):
    if name == "AudioPlayer":
        from .audio_interface import AudioPlayer
        return AudioPlayer
    if name == "DAQRecorder":
        from .daq_interface import DAQRecorder
        return DAQRecorder
    if name in ("ExperimentConfig", "run_experiment", "load_config"):
        import importlib
        mod = importlib.import_module(".stim_record", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "StimulusParams",
    "build_trial_waveform",
    "make_frequency_sweep",
    "make_level_sweep",
    "AudioPlayer",
    "DAQRecorder",
    "DataWriter",
    "load_trial",
    "list_trials",
    "ExperimentConfig",
    "run_experiment",
    "load_config",
]
