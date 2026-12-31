"""Audio capture, resampling, chunking and local WAV recording.

Captures the default WASAPI microphone plus the loopback of the default output
(call/video sound playing on laptop speakers or wired headphones) and mixes
them into a single 16 kHz mono stream for Whisper.
"""

from __future__ import annotations

import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio

# ---------- Settings ----------
TARGET_RATE = 16000
SLICE_SECONDS = 0.2          # read audio in small 0.2s slices
MIN_SPEECH_SECONDS = 0.3     # need at least this much speech before sending a chunk
PAUSE_TO_FLUSH = 0.5         # this much silence ends a chunk (cut at pauses)
MAX_CHUNK_SECONDS = 4.0      # force-send a chunk after this long (responsive captions)
FORCE_CUT_LOOKBACK_SECONDS = 1.2  # at a forced cut, prefer the quietest moment just before
SPEECH_THRESHOLD = 0.01      # peak volume that counts as speech
SHORT_NOISE_RESET_SECONDS = 1.5  # drop bursts quieter/longer than this
# ------------------------------


class AudioError(RuntimeError):
    """Base error for audio capture problems."""


class NoAudioDevicesError(AudioError):
    """Neither microphone nor call-audio loopback is available."""


def resample_to_16k(audio: np.ndarray, orig_rate: int) -> np.ndarray:
    """Whisper needs 16 kHz audio. Convert from the device's real rate."""
    orig_rate = int(orig_rate)
    if orig_rate == TARGET_RATE:
        return audio.astype(np.float32)
    if orig_rate % TARGET_RATE == 0:
        factor = orig_rate // TARGET_RATE
        n = (len(audio) // factor) * factor
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        return audio[:n].reshape(-1, factor).mean(axis=1).astype(np.float32)
    n_out = int(len(audio) * TARGET_RATE / orig_rate)
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    x_new = np.linspace(0, len(audio) - 1, n_out)
    return np.interp(x_new, np.arange(len(audio)), audio).astype(np.float32)


def to_16k(raw: bytes, channels: int, rate: int) -> np.ndarray:
    """Convert raw int16 device bytes to mono float32 at 16 kHz."""
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 2:
        a = a.reshape(-1, 2).mean(axis=1)
    elif channels > 2:
        a = a.reshape(-1, channels).mean(axis=1)
    return resample_to_16k(a, rate)


def mix_audio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mix two mono streams at equal loudness, truncated to the shorter one."""
    n = min(len(a), len(b))
    return (a[:n] + b[:n]) * 0.5


def to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Convert float audio in [-1, 1] to signed 16-bit PCM bytes."""
    frames = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
    return frames.tobytes()


# ---------- Device discovery ----------
@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    rate: int
    channels: int
    is_loopback: bool = False


@dataclass(frozen=True)
class DeviceDiscovery:
    """What Windows offers for capturing a meeting."""

    default_output_name: str | None
    default_output_loopback: AudioDeviceInfo | None
    loopback: AudioDeviceInfo | None
    mic: AudioDeviceInfo | None

    @property
    def source_labels(self) -> list[str]:
        labels: list[str] = []
        if self.loopback is not None:
            labels.append("call audio (others)")
        if self.mic is not None:
            labels.append("microphone (you)")
        return labels

    @property
    def has_any_devices(self) -> bool:
        return self.loopback is not None or self.mic is not None

    @property
    def default_output_capturable(self) -> bool:
        """False when the default output (e.g. Bluetooth) has no loopback."""
        if not self.default_output_name:
            return True
        return self.default_output_loopback is not None

    @property
    def output_warning(self) -> str | None:
        if self.default_output_name and self.default_output_loopback is None:
            return (
                f'Windows sound is going to "{self.default_output_name}", which cannot '
                "be captured (Bluetooth earbuds have no loopback). Switch output to "
                "laptop speakers or wired headphones for call audio."
            )
        return None


def _device_from_info(info, *, is_loopback: bool) -> AudioDeviceInfo | None:
    try:
        return AudioDeviceInfo(
            index=int(info["index"]),
            name=str(info["name"]),
            rate=int(info["defaultSampleRate"]),
            channels=max(1, int(info["maxInputChannels"])),
            is_loopback=is_loopback,
        )
    except (KeyError, TypeError, ValueError):
        return None


def discover_devices(p: pyaudio.PyAudio) -> DeviceDiscovery:
    """Find the default microphone and the loopback matching default output.

    If the default output has no loopback (Bluetooth), falls back to the first
    available loopback so callers can decide whether to warn or continue.
    """
    loopbacks: list[AudioDeviceInfo] = []
    try:
        for raw in p.get_loopback_device_info_generator():
            info = _device_from_info(raw, is_loopback=True)
            if info is not None:
                loopbacks.append(info)
    except Exception:
        pass

    wasapi_info = None
    try:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    except Exception:
        wasapi_info = None

    default_output_name: str | None = None
    mic: AudioDeviceInfo | None = None
    if wasapi_info:
        try:
            default_out = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            default_output_name = str(default_out["name"])
        except Exception:
            default_output_name = None
        try:
            mic_info = p.get_device_info_by_index(wasapi_info["defaultInputDevice"])
            mic = _device_from_info(mic_info, is_loopback=False)
        except Exception:
            mic = None

    default_output_loopback: AudioDeviceInfo | None = None
    if default_output_name:
        for dev in loopbacks:
            if default_output_name in dev.name:
                default_output_loopback = dev
                break

    selected_loopback = default_output_loopback or (loopbacks[0] if loopbacks else None)
    return DeviceDiscovery(
        default_output_name=default_output_name,
        default_output_loopback=default_output_loopback,
        loopback=selected_loopback,
        mic=mic,
    )


# ---------- Capture ----------
class AudioCapture:
    """Opens mic + loopback streams and yields mixed 16 kHz slices."""

    def __init__(
        self,
        pa: pyaudio.PyAudio | None = None,
        slice_seconds: float = SLICE_SECONDS,
    ) -> None:
        if slice_seconds <= 0:
            raise ValueError("slice_seconds must be positive")
        self._pa = pa if pa is not None else pyaudio.PyAudio()
        self._owns_pa = pa is None
        self.slice_seconds = float(slice_seconds)
        self._slice_samples = max(1, int(round(TARGET_RATE * self.slice_seconds)))
        self._mic_stream = None
        self._lb_stream = None
        self._mic_info: tuple[int, int] | None = None
        self._lb_info: tuple[int, int] | None = None
        self._lb_buffer = np.zeros(0, dtype=np.float32)
        self._lb_starved = 0
        self._last_lb_poll: float | None = None
        # Raw bytes pushed by the loopback stream's audio callback.
        self._lb_chunks: list[bytes] = []
        self._lb_lock = threading.Lock()
        self.devices: DeviceDiscovery | None = None

    def open(self) -> DeviceDiscovery:
        if self._pa is None:
            raise AudioError("Audio capture is closed.")
        discovery = discover_devices(self._pa)
        self.devices = discovery
        if not discovery.has_any_devices:
            raise NoAudioDevicesError("No audio devices found.")

        if discovery.loopback is not None:
            dev = discovery.loopback
            # Loopback runs in callback (non-blocking) mode: WASAPI loopback
            # delivers nothing while the output is silent, and a blocking
            # read() on it can hang forever (including during a busy stream).
            stream = None
            try:
                stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=dev.channels,
                    rate=dev.rate,
                    input=True,
                    input_device_index=dev.index,
                    frames_per_buffer=int(dev.rate * self.slice_seconds),
                    stream_callback=self._on_loopback_data,
                    start=False,
                )
                stream.start_stream()
                self._lb_stream = stream
                self._lb_info = (dev.rate, dev.channels)
            except Exception:
                if stream is not None:
                    for closer in ("stop_stream", "close"):
                        try:
                            getattr(stream, closer)()
                        except Exception:
                            pass
                self._lb_stream = None
                self._lb_info = None

        if discovery.mic is not None:
            dev = discovery.mic
            try:
                stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=dev.channels,
                    rate=dev.rate,
                    input=True,
                    input_device_index=dev.index,
                    frames_per_buffer=int(dev.rate * self.slice_seconds),
                )
                self._mic_stream = stream
                self._mic_info = (dev.rate, dev.channels)
            except Exception:
                self._mic_stream = None
                self._mic_info = None

        if self._mic_stream is None and self._lb_stream is None:
            self.close()
            raise AudioError("Could not open any audio device.")
        return discovery

    @property
    def source_labels(self) -> list[str]:
        labels: list[str] = []
        if self._lb_stream is not None:
            labels.append("call audio (others)")
        if self._mic_stream is not None:
            labels.append("microphone (you)")
        return labels

    @property
    def has_mic(self) -> bool:
        return self._mic_stream is not None and self._mic_info is not None

    @property
    def has_loopback(self) -> bool:
        return self._lb_stream is not None and self._lb_info is not None

    def drop_loopback(self) -> None:
        """Stop capturing call audio and keep only the microphone.

        Used when Windows plays to Bluetooth earbuds, which have no loopback.
        The loopback stream runs in callback mode, so closing it here (from
        the capture thread) is safe.
        """
        stream = self._lb_stream
        self._lb_stream = None
        self._lb_info = None
        with self._lb_lock:
            self._lb_chunks = []
        self._lb_buffer = np.zeros(0, dtype=np.float32)
        self._lb_starved = 0
        if stream is not None:
            self._close_stream(stream)

    @staticmethod
    def _close_stream(stream) -> None:
        for closer in ("stop_stream", "close"):
            try:
                getattr(stream, closer)()
            except Exception:
                pass

    @staticmethod
    def _fit(samples: np.ndarray, n: int) -> np.ndarray:
        """Pad with silence or trim so the slice is exactly ``n`` samples."""
        if len(samples) == n:
            return samples
        if len(samples) > n:
            return samples[:n]
        out = np.zeros(n, dtype=np.float32)
        out[: len(samples)] = samples
        return out

    def _frames_for_slice(self, rate: int) -> int:
        return max(1, int(round(self._slice_samples * rate / TARGET_RATE)))

    def _read_mic(self) -> np.ndarray | None:
        if self._mic_stream is None or self._mic_info is None:
            return None
        rate, channels = self._mic_info
        n = self._frames_for_slice(rate)
        raw = self._mic_stream.read(n, exception_on_overflow=False)
        return to_16k(raw, channels, rate)

    def _on_loopback_data(self, in_data, frame_count, time_info, status):
        """PortAudio callback (audio thread): stash raw loopback bytes only."""
        if in_data:
            try:
                with self._lb_lock:
                    self._lb_chunks.append(in_data)
                    # Keep the backlog bounded (~2 s) if the reader falls behind.
                    if len(self._lb_chunks) > 100:
                        del self._lb_chunks[:50]
            except Exception:
                pass
        return (None, pyaudio.paContinue)

    def _read_loopback(self) -> np.ndarray | None:
        """Drain loopback data pushed by the callback; never blocks.

        Returns buffered 16 kHz samples (possibly fewer than a full slice),
        or None when nothing is buffered (output is silent).
        """
        if self._lb_stream is None or self._lb_info is None:
            return None
        rate, channels = self._lb_info
        with self._lb_lock:
            chunks = self._lb_chunks
            self._lb_chunks = []
        if chunks:
            data = to_16k(b"".join(chunks), channels, rate)
            if len(self._lb_buffer):
                self._lb_buffer = np.concatenate([self._lb_buffer, data])
            else:
                self._lb_buffer = data
            # Bound latency: never keep more than four slices buffered.
            max_keep = self._slice_samples * 4
            if len(self._lb_buffer) > max_keep:
                self._lb_buffer = self._lb_buffer[-max_keep:]
        return self._lb_buffer if len(self._lb_buffer) else None

    def read_slice(self) -> np.ndarray | None:
        """Return one fixed-size 16 kHz mono slice, or None if closed.

        While both streams are open they are mixed at equal loudness. If the
        loopback is silent (nothing playing on the output) its half is zeros,
        so the microphone still flows and transcription keeps working.
        """
        has_mic = self.has_mic
        has_lb = self.has_loopback
        if not has_mic and not has_lb:
            return None

        # Pace loopback-only capture so polling doesn't spin the CPU.
        if has_lb and not has_mic:
            now = time.monotonic()
            if self._last_lb_poll is not None:
                remaining = self.slice_seconds - (now - self._last_lb_poll)
                if remaining > 0:
                    time.sleep(remaining)
            self._last_lb_poll = time.monotonic()

        n = self._slice_samples
        zeros = np.zeros(n, dtype=np.float32)

        mic = self._fit(self._read_mic(), n) if has_mic else zeros
        lb = self._read_loopback() if has_lb else None
        lb_slice = zeros
        if lb is not None:
            if len(lb) >= n:
                lb_slice = lb[:n].copy()
                self._lb_buffer = lb[n:]
                self._lb_starved = 0
            else:
                # Partial slice: keep buffering, but don't hold a short tail
                # (e.g. the end of a sound) forever — after two calls without
                # enough data, play what we have padded with silence.
                self._lb_starved += 1
                if self._lb_starved >= 2:
                    lb_slice = self._fit(self._lb_buffer, n)
                    self._lb_buffer = np.zeros(0, dtype=np.float32)
                    self._lb_starved = 0

        if has_mic and has_lb:
            return mix_audio(mic, lb_slice)
        if has_mic:
            return mic
        return lb_slice

    def close(self) -> None:
        self.drop_loopback()
        stream = self._mic_stream
        self._mic_stream = None
        self._mic_info = None
        if stream is not None:
            self._close_stream(stream)
        self._lb_info = None
        self._last_lb_poll = None
        if self._owns_pa and self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
        self._pa = None

    def __enter__(self) -> "AudioCapture":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


# ---------- Chunking ----------
class SpeechChunker:
    """Pause-based chunker: emit after a pause or after a short nonstop run.

    Feed it consecutive 16 kHz mono slices. It returns a finished speech chunk
    when ready, otherwise ``None``. A forced cut (``max_chunk_seconds``) is
    placed at the quietest slice in the last ``force_cut_lookback_seconds``
    so it lands between words rather than in the middle of one; the audio
    after the cut stays buffered for the next chunk.
    """

    def __init__(
        self,
        *,
        rate: int = TARGET_RATE,
        threshold: float = SPEECH_THRESHOLD,
        min_speech_seconds: float = MIN_SPEECH_SECONDS,
        pause_to_flush: float = PAUSE_TO_FLUSH,
        max_chunk_seconds: float = MAX_CHUNK_SECONDS,
        force_cut_lookback_seconds: float = FORCE_CUT_LOOKBACK_SECONDS,
        short_noise_reset_seconds: float = SHORT_NOISE_RESET_SECONDS,
    ) -> None:
        self.rate = int(rate)
        self.threshold = float(threshold)
        self.min_speech_seconds = float(min_speech_seconds)
        self.pause_to_flush = float(pause_to_flush)
        self.max_chunk_seconds = float(max_chunk_seconds)
        self.force_cut_lookback_seconds = float(force_cut_lookback_seconds)
        self.short_noise_reset_seconds = float(short_noise_reset_seconds)
        self.reset()

    def reset(self) -> None:
        self._chunk: list[np.ndarray] = []
        self._levels: list[float] = []
        self._durations: list[float] = []
        self._chunk_seconds = 0.0
        self._speech_seconds = 0.0
        self._silence_seconds = 0.0
        self._in_chunk = False

    def _force_cut(self) -> int:
        """How many buffered slices to emit now (at least 1, at most all).

        Looks back over at most ``force_cut_lookback_seconds`` and ends the
        chunk at the quietest slice found (the current end on a tie), so the
        cut falls between words when there is any dip in volume.
        """
        n = len(self._chunk)
        if n <= 1:
            return n
        best_index = n - 1
        best_level = self._levels[-1]
        removed_seconds = 0.0  # duration of slices after the candidate index
        i = n - 2
        while i >= 0:
            suffix = removed_seconds + self._durations[i + 1]
            if suffix > self.force_cut_lookback_seconds:
                break
            # Keep enough speech in the part that is sent now.
            if self._chunk_seconds - suffix < max(self.min_speech_seconds, 0.5):
                break
            if self._levels[i] < best_level:
                best_level = self._levels[i]
                best_index = i
            removed_seconds = suffix
            i -= 1
        return best_index + 1

    def _emit(self, force: bool = False) -> np.ndarray | None:
        if not self._chunk:
            self.reset()
            return None
        cut = self._force_cut() if force else len(self._chunk)
        if 0 < cut < len(self._chunk):
            emitted = np.concatenate(self._chunk[:cut])
            rest_chunks = self._chunk[cut:]
            rest_levels = self._levels[cut:]
            rest_durations = self._durations[cut:]
            self._chunk = rest_chunks
            self._levels = rest_levels
            self._durations = rest_durations
            self._chunk_seconds = float(sum(rest_durations))
            self._speech_seconds = float(
                sum(
                    dur
                    for dur, level in zip(rest_durations, rest_levels)
                    if level >= self.threshold
                )
            )
            trailing_quiet = 0.0
            for dur, level in zip(reversed(rest_durations), reversed(rest_levels)):
                if level < self.threshold:
                    trailing_quiet += dur
                else:
                    break
            self._silence_seconds = trailing_quiet
            self._in_chunk = True
            return emitted
        chunk = np.concatenate(self._chunk)
        self.reset()
        return chunk

    def feed(self, audio: np.ndarray) -> np.ndarray | None:
        if audio is None or len(audio) == 0:
            return None

        dur = len(audio) / self.rate
        level = float(np.abs(audio).max())
        is_speech = level >= self.threshold

        if not self._in_chunk:
            if not is_speech:
                return None  # discard silence before speech starts
            self._in_chunk = True

        self._chunk.append(audio)
        self._levels.append(level)
        self._durations.append(dur)
        self._chunk_seconds += dur
        if is_speech:
            self._speech_seconds += dur
            self._silence_seconds = 0.0
        else:
            self._silence_seconds += dur

        if self._silence_seconds >= self.pause_to_flush:
            if self._speech_seconds >= self.min_speech_seconds:
                return self._emit()  # natural pause: send the chunk
            if self._silence_seconds >= self.short_noise_reset_seconds:
                self.reset()  # only noise / too short: throw it away
                return None

        if self._chunk_seconds >= self.max_chunk_seconds:
            return self._emit(force=True)  # long nonstop speech: send it now

        return None

    def flush(self) -> np.ndarray | None:
        """Called on Stop: return any remaining speech that is long enough."""
        if self._in_chunk and self._speech_seconds >= self.min_speech_seconds:
            return self._emit()
        self.reset()
        return None


# ---------- Local WAV recording ----------
class WavRecorder:
    """Writes mono 16 kHz 16-bit WAV locally for the Second Pass."""

    def __init__(
        self,
        path: str | Path,
        rate: int = TARGET_RATE,
        channels: int = 1,
    ) -> None:
        self.path = Path(path)
        self.rate = int(rate)
        self.channels = int(channels)
        self._wav: wave.Wave_write | None = None

    @property
    def is_open(self) -> bool:
        return self._wav is not None

    def open(self) -> "WavRecorder":
        if self._wav is not None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        w = wave.open(str(self.path), "wb")
        w.setnchannels(self.channels)
        w.setsampwidth(2)
        w.setframerate(self.rate)
        self._wav = w
        return self

    def write(self, audio: np.ndarray) -> None:
        if self._wav is None:
            raise AudioError("Recorder is not open.")
        self._wav.writeframes(to_pcm16_bytes(audio))

    def close(self) -> None:
        w = self._wav
        self._wav = None
        if w is not None:
            try:
                w.close()
            except Exception:
                pass

    def __enter__(self) -> "WavRecorder":
        return self.open()

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def new_recording_path(recordings_dir: str | Path, when: float | None = None) -> Path:
    """Return a timestamped WAV path inside ``recordings_dir``."""
    ts = time.strftime(
        "%Y%m%d_%H%M%S",
        time.localtime(when) if when is not None else time.localtime(),
    )
    return Path(recordings_dir) / f"meeting_{ts}.wav"
