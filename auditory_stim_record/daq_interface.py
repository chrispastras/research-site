"""NI USB DAQ interface for neural signal recording and TTL sync output."""

import numpy as np
import nidaqmx
from nidaqmx.constants import (
    AcquisitionType,
    TerminalConfiguration,
    Edge,
    LineGrouping,
)
from nidaqmx.stream_readers import AnalogMultiChannelReader
import logging

log = logging.getLogger(__name__)


def list_devices() -> list[str]:
    """Return names of all NI DAQ devices detected by the system."""
    system = nidaqmx.system.System.local()
    names = [dev.name for dev in system.devices]
    if not names:
        log.warning("No NI DAQ devices found.")
    return names


class DAQRecorder:
    """
    Records analog input channels from a NI USB DAQ for one trial.

    Parameters
    ----------
    device : str
        NI device name, e.g. "Dev1".
    ai_channels : list[str]
        Physical channel specs relative to the device, e.g. ["ai0", "ai1"].
        Channel 0 is assumed to be neural; additional channels can be used
        for a loopback audio monitor, photodiode, etc.
    sample_rate : int
        Acquisition sample rate in Hz. 30 kHz is typical for neural recording.
    n_samples : int
        Number of samples to acquire per trial (pre + stim + post).
    terminal_config : str
        "RSE", "NRSE", or "DIFF" (default "DIFF").
    voltage_range : tuple[float, float]
        Min/max input range in volts (e.g. (-10, 10)).
    do_channel : str | None
        Digital output channel for TTL sync pulse, e.g. "port0/line0".
        Set None to disable TTL output.
    ttl_onset_sample : int
        Sample index (within the trial) at which to raise the TTL.
        Should align with stimulus onset (= pre_stim * sample_rate).
    ttl_duration_samples : int
        Duration of the TTL pulse in samples.
    """

    _TERMINAL_MAP = {
        "RSE": TerminalConfiguration.RSE,
        "NRSE": TerminalConfiguration.NRSE,
        "DIFF": TerminalConfiguration.DIFF,
    }

    def __init__(
        self,
        device: str = "Dev1",
        ai_channels: list[str] | None = None,
        sample_rate: int = 30000,
        n_samples: int = 9000,
        terminal_config: str = "DIFF",
        voltage_range: tuple[float, float] = (-10.0, 10.0),
        do_channel: str | None = "port0/line0",
        ttl_onset_sample: int = 3000,
        ttl_duration_samples: int = 300,
    ):
        self.device = device
        self.ai_channels = ai_channels or ["ai0"]
        self.sample_rate = sample_rate
        self.n_samples = n_samples
        self.terminal_config = self._TERMINAL_MAP[terminal_config.upper()]
        self.voltage_range = voltage_range
        self.do_channel = do_channel
        self.ttl_onset_sample = ttl_onset_sample
        self.ttl_duration_samples = ttl_duration_samples

        self._n_channels = len(self.ai_channels)
        log.info(
            "DAQ: %s | channels: %s | rate: %d Hz | samples/trial: %d",
            device, self.ai_channels, sample_rate, n_samples,
        )

    # ------------------------------------------------------------------
    # Trial acquisition
    # ------------------------------------------------------------------

    def acquire_trial(self) -> np.ndarray:
        """
        Acquire one trial of data and optionally output a TTL sync pulse.

        Returns
        -------
        data : np.ndarray, shape (n_channels, n_samples)
            Raw voltages for each channel.
        """
        data = np.zeros((self._n_channels, self.n_samples), dtype=np.float64)
        reader = None

        with nidaqmx.Task() as ai_task:
            for ch in self.ai_channels:
                ai_task.ai_channels.add_ai_voltage_chan(
                    f"{self.device}/{ch}",
                    terminal_config=self.terminal_config,
                    min_val=self.voltage_range[0],
                    max_val=self.voltage_range[1],
                )

            ai_task.timing.cfg_samp_clk_timing(
                rate=self.sample_rate,
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=self.n_samples,
            )

            reader = AnalogMultiChannelReader(ai_task.in_stream)

            if self.do_channel:
                self._output_ttl_async(ai_task)

            ai_task.start()
            reader.read_many_sample(
                data,
                number_of_samples_per_channel=self.n_samples,
                timeout=self.n_samples / self.sample_rate + 5.0,
            )

        return data

    # ------------------------------------------------------------------
    # TTL sync pulse
    # ------------------------------------------------------------------

    def _output_ttl_async(self, ai_task: nidaqmx.Task) -> None:
        """
        Configure a retriggerable digital output that fires a TTL pulse
        aligned to the AI acquisition clock.

        Implementation: write the TTL pattern to a DO task that shares the
        same sample clock as the AI task (co-timed via the internal timebase).
        """
        try:
            do_task = nidaqmx.Task()
            do_task.do_channels.add_do_chan(
                f"{self.device}/{self.do_channel}",
                line_grouping=LineGrouping.CHAN_PER_LINE,
            )
            # Use the AI sample clock as the DO sample clock so they are
            # hardware-synchronised.
            do_task.timing.cfg_samp_clk_timing(
                rate=self.sample_rate,
                source=f"/{self.device}/ai/SampleClock",
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=self.n_samples,
            )

            pattern = np.zeros(self.n_samples, dtype=np.uint8)
            onset = self.ttl_onset_sample
            offset = onset + self.ttl_duration_samples
            pattern[onset:offset] = 1

            do_task.write(pattern.tolist(), auto_start=False)
            do_task.start()
            # Let the AI task's start trigger also start the DO task implicitly
            # via the shared clock; do_task.close() is called after ai_task
            # finishes in the caller.
            ai_task.register_done_event(lambda *_: do_task.close())
        except Exception as exc:
            log.warning("TTL output failed (continuing without sync): %s", exc)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def trial_duration(self) -> float:
        return self.n_samples / self.sample_rate

    def channel_labels(self) -> list[str]:
        return [f"{self.device}/{ch}" for ch in self.ai_channels]
