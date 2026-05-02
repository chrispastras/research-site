"""External soundcard interface via sounddevice."""

import numpy as np
import sounddevice as sd
import threading
import logging

log = logging.getLogger(__name__)


def list_devices() -> None:
    """Print available audio devices to stdout."""
    print(sd.query_devices())


def find_device(name_substring: str) -> int:
    """Return device index for the first device whose name contains name_substring."""
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if name_substring.lower() in dev["name"].lower():
            return i
    raise RuntimeError(
        f"No audio device containing {name_substring!r} found.\n"
        f"Available devices:\n{sd.query_devices()}"
    )


class AudioPlayer:
    """
    Plays trial waveforms through an external soundcard.

    The waveform must be a 1-D float32/float64 array normalised to [-1, 1].
    Playback is blocking by default; use start_async / wait for non-blocking use.
    """

    def __init__(
        self,
        device: int | str,
        sample_rate: int = 192000,
        channels: int = 1,
        latency: str = "low",
    ):
        if isinstance(device, str):
            device = find_device(device)
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self.latency = latency
        self._stream: sd.OutputStream | None = None
        self._event = threading.Event()

        dev_info = sd.query_devices(device)
        log.info("Audio device: %s (index %d)", dev_info["name"], device)
        log.info("Sample rate: %d Hz, channels: %d", sample_rate, channels)

    # ------------------------------------------------------------------
    # Blocking playback
    # ------------------------------------------------------------------

    def play(self, waveform: np.ndarray) -> None:
        """Play waveform and block until playback completes."""
        wav = self._prepare(waveform)
        sd.play(wav, samplerate=self.sample_rate, device=self.device,
                blocking=True, latency=self.latency)

    # ------------------------------------------------------------------
    # Non-blocking playback (for synchronisation with DAQ)
    # ------------------------------------------------------------------

    def start_async(self, waveform: np.ndarray) -> None:
        """Start playback without blocking. Call wait() to synchronise."""
        wav = self._prepare(waveform)
        self._event.clear()

        def _callback(outdata, frames, time, status):
            if status:
                log.warning("Sounddevice status: %s", status)

        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            device=self.device,
            channels=self.channels,
            dtype="float32",
            latency=self.latency,
            finished_callback=self._event.set,
        )
        with self._stream:
            self._stream.write(wav.astype(np.float32))

    def wait(self, timeout: float | None = None) -> bool:
        """Block until async playback completes. Returns True if finished in time."""
        return self._event.wait(timeout=timeout)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _prepare(self, waveform: np.ndarray) -> np.ndarray:
        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim == 1 and self.channels > 1:
            wav = np.column_stack([wav] * self.channels)
        clipped = np.clip(wav, -1.0, 1.0)
        if not np.array_equal(clipped, wav):
            log.warning("Waveform clipped — check level and calibration settings.")
        return clipped

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
