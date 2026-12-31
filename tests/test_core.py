"""Unit tests for the Phase 1 core modules (no mic, no Whisper download needed)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import audio, paths, transcriber, words  # noqa: E402


# ======================================================================
# Audio helpers
# ======================================================================
class ResampleTests(unittest.TestCase):
    def test_48k_to_16k_averages_blocks(self):
        data = np.zeros(48000, dtype=np.float32)
        data[0:3] = [0.0, 0.5, 1.0]
        out = audio.resample_to_16k(data, 48000)
        self.assertEqual(len(out), 16000)
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0]), 0.5, places=6)

    def test_44100_to_16k_length_and_constant(self):
        data = np.full(44100, 0.25, dtype=np.float32)
        out = audio.resample_to_16k(data, 44100)
        self.assertEqual(len(out), 16000)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.allclose(out, 0.25, atol=1e-5))

    def test_16k_passthrough_returns_float32(self):
        data = np.array([0.1, -0.2], dtype=np.float64)
        out = audio.resample_to_16k(data, 16000)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.allclose(out, [0.1, -0.2], atol=1e-6))

    def test_to_16k_stereo_int16(self):
        frames = np.full((9600, 2), 16384, dtype=np.int16)  # 0.2s @ 48k stereo
        out = audio.to_16k(frames.tobytes(), channels=2, rate=48000)
        self.assertEqual(len(out), 3200)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.allclose(out, 0.5, atol=1e-6))


class SpeechChunkerTests(unittest.TestCase):
    N = 3200  # 0.2s at 16 kHz

    def speech(self, amp: float = 0.05) -> np.ndarray:
        return np.full(self.N, amp, dtype=np.float32)

    def quiet(self) -> np.ndarray:
        return np.zeros(self.N, dtype=np.float32)

    def test_discards_leading_silence_then_flushes_on_pause(self):
        chunker = audio.SpeechChunker()
        for _ in range(5):
            self.assertIsNone(chunker.feed(self.quiet()))
        for _ in range(2):
            self.assertIsNone(chunker.feed(self.speech()))
        self.assertIsNone(chunker.feed(self.quiet()))
        self.assertIsNone(chunker.feed(self.quiet()))
        chunk = chunker.feed(self.quiet())  # 3rd quiet slice: 0.6s >= 0.5s
        self.assertIsNotNone(chunk)
        self.assertEqual(len(chunk), 5 * self.N)  # 2 speech + 3 quiet slices
        # state was reset; silence alone produces nothing
        self.assertIsNone(chunker.feed(self.quiet()))

    def test_short_burst_is_discarded(self):
        chunker = audio.SpeechChunker()
        self.assertIsNone(chunker.feed(self.speech()))  # only 0.2s of speech
        for _ in range(8):  # 1.6s of silence -> noise reset
            self.assertIsNone(chunker.feed(self.quiet()))
        self.assertIsNone(chunker.feed(self.speech()))
        self.assertIsNone(chunker.feed(self.speech()))
        self.assertIsNone(chunker.feed(self.quiet()))
        self.assertIsNone(chunker.feed(self.quiet()))
        chunk = chunker.feed(self.quiet())
        self.assertIsNotNone(chunk)
        self.assertEqual(len(chunk), 5 * self.N)  # old burst was dropped

    def test_quiet_below_threshold_is_ignored(self):
        chunker = audio.SpeechChunker()
        for _ in range(5):
            self.assertIsNone(chunker.feed(self.speech(amp=0.009)))
        self.assertIsNone(chunker.flush())

    def test_nonstop_speech_is_force_flushed_near_max_chunk(self):
        # Live captions flush long monologues quickly (4 s, not 8 s).
        self.assertLessEqual(audio.MAX_CHUNK_SECONDS, 4.0)
        chunker = audio.SpeechChunker()
        result = None
        count = 0
        expected = int(round(audio.MAX_CHUNK_SECONDS / 0.2))
        for i in range(expected + 6):
            out = chunker.feed(self.speech())
            if i < expected - 1:
                self.assertIsNone(out)
            if out is not None:
                result = out
                count = i + 1
                break
        self.assertIsNotNone(result)
        self.assertIn(count, (expected, expected + 1))
        self.assertEqual(len(result), count * self.N)

    def test_forced_cut_lands_on_the_quietest_slice_and_keeps_the_rest(self):
        def level(amp: float) -> np.ndarray:
            return np.full(self.N, amp, dtype=np.float32)

        chunker = audio.SpeechChunker(
            max_chunk_seconds=1.0, force_cut_lookback_seconds=0.6
        )
        # 5 slices = 1.0 s. The quietest moment is 0.2 s before the end.
        out = None
        for amp in (0.06, 0.06, 0.06, 0.02, 0.08):
            out = chunker.feed(level(amp))
        self.assertIsNotNone(out)
        self.assertEqual(len(out), 4 * self.N)  # cut right after the quiet slice
        self.assertTrue(np.all(out[: 3 * self.N] == 0.06))
        self.assertTrue(np.all(out[3 * self.N:] == 0.02))

        # The leftover (0.08) is kept and sent with the next 4 slices.
        chunks = []
        for amp in (0.05, 0.05, 0.05, 0.05):
            got = chunker.feed(level(amp))
            if got is not None:
                chunks.append(got)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(chunks[0]), 5 * self.N)
        self.assertTrue(np.all(chunks[0][: self.N] == 0.08))
        self.assertTrue(np.all(chunks[0][self.N:] == 0.05))

    def test_flush_on_stop_returns_remaining_speech(self):
        chunker = audio.SpeechChunker()
        self.assertIsNone(chunker.feed(self.speech()))
        self.assertIsNone(chunker.feed(self.speech()))
        remaining = chunker.flush()
        self.assertIsNotNone(remaining)
        self.assertEqual(len(remaining), 2 * self.N)
        self.assertIsNone(chunker.flush())

    def test_flush_on_stop_drops_too_short_speech(self):
        chunker = audio.SpeechChunker()
        self.assertIsNone(chunker.feed(self.speech()))
        self.assertIsNone(chunker.flush())


class WavRecorderTests(unittest.TestCase):
    def test_records_mono_16k_wav(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "nested" / "meeting.wav"
            speech = np.full(3200, 0.05, dtype=np.float32)
            quiet = np.zeros(3200, dtype=np.float32)
            with audio.WavRecorder(path) as rec:
                self.assertTrue(rec.is_open)
                rec.write(speech)
                rec.write(quiet)
            self.assertFalse(rec.is_open)

            w = wave.open(str(path), "rb")
            try:
                self.assertEqual(w.getnchannels(), 1)
                self.assertEqual(w.getsampwidth(), 2)
                self.assertEqual(w.getframerate(), 16000)
                self.assertEqual(w.getnframes(), 6400)
                frames = np.frombuffer(w.readframes(6400), dtype=np.int16)
            finally:
                w.close()
            self.assertTrue(np.all(frames[:3200] == 1638))  # 0.05 * 32768
            self.assertTrue(np.all(frames[3200:] == 0))

    def test_write_when_closed_raises(self):
        with tempfile.TemporaryDirectory() as td:
            rec = audio.WavRecorder(Path(td) / "x.wav")
            with self.assertRaises(audio.AudioError):
                rec.write(np.zeros(10, dtype=np.float32))

    def test_new_recording_path_uses_timestamp(self):
        when = 1700000000.0
        expected = "meeting_" + time.strftime("%Y%m%d_%H%M%S", time.localtime(when)) + ".wav"
        p = audio.new_recording_path(r"C:\tmp\rec", when=when)
        self.assertEqual(p.name, expected)
        self.assertEqual(p.parent, Path(r"C:\tmp\rec"))


# ======================================================================
# Device discovery / capture using fakes (no real audio hardware)
# ======================================================================
def _dev_info(index: int, name: str, rate: int = 48000, channels: int = 2) -> dict:
    return {
        "index": index,
        "name": name,
        "defaultSampleRate": rate,
        "maxInputChannels": channels,
    }


class FakeStream:
    """Blocking microphone stream."""

    def __init__(self, value: int, channels: int = 1):
        self.value = int(value)
        self.channels = int(channels)
        self.stopped = False
        self.closed = False
        self.reads = 0

    def read(self, n: int, exception_on_overflow: bool = False) -> bytes:
        self.reads += n
        # Device reads return interleaved frames: n frames * channels samples.
        return np.full(n * self.channels, self.value, dtype=np.int16).tobytes()

    def stop_stream(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class FakeCallbackStream:
    """Loopback stream in callback mode (simulates the PortAudio audio thread)."""

    def __init__(self, callback, value: int, channels: int, frames_per_buffer: int, initial_frames=None):
        self.callback = callback
        self.value = int(value)
        self.channels = max(1, int(channels))
        self.frames_per_buffer = int(frames_per_buffer)
        self.initial_frames = (
            self.frames_per_buffer if initial_frames is None else int(initial_frames)
        )
        self.started = False
        self.stopped = False
        self.closed = False
        self.total_frames = 0

    def start_stream(self) -> None:
        if self.started:
            return
        self.started = True
        self.pump(self.initial_frames)

    def pump(self, frames: int) -> None:
        """Deliver ``frames`` frames to the callback, as the audio thread would."""
        frames = int(frames)
        if frames <= 0 or self.closed:
            return
        self.total_frames += frames
        raw = np.full(frames * self.channels, self.value, dtype=np.int16).tobytes()
        self.callback(raw, frames, None, 0)

    def stop_stream(self) -> None:
        self.stopped = True
        self.started = False

    def close(self) -> None:
        self.closed = True


class FakePyAudio:
    def __init__(
        self,
        *,
        default_out,
        default_in,
        devices=None,
        loopbacks=None,
        sample_values=None,
        initial_frames=None,
    ):
        self.default_out = default_out
        self.default_in = default_in
        self.devices = devices or {}
        self.loopbacks = loopbacks or []
        self.sample_values = sample_values or {}
        self.initial_frames = initial_frames or {}
        self.opened = []
        self.streams = []
        self.terminated = False

    def get_host_api_info_by_type(self, _api):
        return {
            "defaultOutputDevice": self.default_out,
            "defaultInputDevice": self.default_in,
        }

    def get_loopback_device_info_generator(self):
        return iter(self.loopbacks)

    def get_device_info_by_index(self, idx):
        return self.devices[idx]

    def open(self, **kwargs):
        self.opened.append(kwargs)
        idx = kwargs["input_device_index"]
        value = self.sample_values.get(idx, 0)
        channels = int(kwargs.get("channels", 1))
        callback = kwargs.get("stream_callback")
        if callback is not None:
            stream = FakeCallbackStream(
                callback,
                value,
                channels,
                int(kwargs.get("frames_per_buffer", 9600)),
                initial_frames=self.initial_frames.get(idx),
            )
            if kwargs.get("start", True):
                stream.start_stream()
        else:
            stream = FakeStream(value, channels=channels)
        self.streams.append(stream)
        return stream

    def terminate(self):
        self.terminated = True


class DeviceDiscoveryTests(unittest.TestCase):
    def _realtek_fake(self, output_name: str = "Speaker/HP (Realtek High Definition Audio)"):
        devices = {
            1: _dev_info(1, output_name),
            2: _dev_info(2, "Microphone Array (Realtek High Definition Audio)"),
        }
        loopbacks = [_dev_info(10, "Speaker/HP (Realtek High Definition Audio) [Loopback]")]
        return FakePyAudio(default_out=1, default_in=2, devices=devices, loopbacks=loopbacks)

    def test_default_output_with_matching_loopback(self):
        d = audio.discover_devices(self._realtek_fake())
        self.assertEqual(d.loopback.index, 10)
        self.assertTrue(d.loopback.is_loopback)
        self.assertEqual(d.loopback.rate, 48000)
        self.assertEqual(d.loopback.channels, 2)
        self.assertEqual(d.mic.index, 2)
        self.assertEqual(d.default_output_loopback.index, 10)
        self.assertTrue(d.default_output_capturable)
        self.assertIsNone(d.output_warning)
        self.assertEqual(d.source_labels, ["call audio (others)", "microphone (you)"])
        self.assertTrue(d.has_any_devices)

    def test_bluetooth_default_output_warns_and_falls_back(self):
        d = audio.discover_devices(self._realtek_fake("realme Buds T200 Lite"))
        self.assertIsNone(d.default_output_loopback)
        self.assertEqual(d.loopback.index, 10)  # fallback first loopback
        self.assertFalse(d.default_output_capturable)
        self.assertIsNotNone(d.output_warning)
        self.assertIn("realme Buds T200 Lite", d.output_warning)
        self.assertIn("Bluetooth", d.output_warning)

    def test_no_devices(self):
        d = audio.discover_devices(FakePyAudio(default_out=1, default_in=2))
        self.assertIsNone(d.loopback)
        self.assertIsNone(d.mic)
        self.assertFalse(d.has_any_devices)
        self.assertEqual(d.source_labels, [])
        self.assertIsNone(d.output_warning)

    def test_missing_mic_still_finds_loopback(self):
        devices = {1: _dev_info(1, "Speaker/HP (Realtek High Definition Audio)")}
        loopbacks = [_dev_info(10, "Speaker/HP (Realtek High Definition Audio) [Loopback]")]
        fake = FakePyAudio(
            default_out=1,
            default_in=999,  # missing mic index
            devices=devices,
            loopbacks=loopbacks,
        )
        d = audio.discover_devices(fake)
        self.assertIsNone(d.mic)
        self.assertEqual(d.loopback.index, 10)
        self.assertEqual(d.source_labels, ["call audio (others)"])


class AudioCaptureTests(unittest.TestCase):
    def _capture_fake(self, initial_frames=None):
        devices = {
            1: _dev_info(1, "Speaker/HP (Realtek High Definition Audio)"),
            2: _dev_info(2, "Microphone Array (Realtek High Definition Audio)"),
        }
        loopbacks = [_dev_info(10, "Speaker/HP (Realtek High Definition Audio) [Loopback]")]
        return FakePyAudio(
            default_out=1,
            default_in=2,
            devices=devices,
            loopbacks=loopbacks,
            sample_values={2: 16384, 10: 16384},  # 0.5 full-scale on both
            initial_frames=initial_frames,
        )

    def test_open_read_slice_mixes_mic_and_loopback(self):
        fake = self._capture_fake()
        cap = audio.AudioCapture(pa=fake, slice_seconds=0.2)
        disc = cap.open()
        self.assertEqual(disc.loopback.index, 10)
        self.assertEqual(len(fake.opened), 2)
        by_index = {c["input_device_index"]: c for c in fake.opened}
        self.assertEqual(by_index[10]["rate"], 48000)
        self.assertEqual(by_index[10]["channels"], 2)
        self.assertEqual(by_index[10]["frames_per_buffer"], 9600)
        self.assertTrue(by_index[10]["input"])
        # Loopback uses callback mode; microphone stays blocking.
        self.assertIn("stream_callback", by_index[10])
        self.assertNotIn("stream_callback", by_index[2])
        self.assertEqual(by_index[2]["rate"], 48000)

        slice_ = cap.read_slice()
        self.assertIsNotNone(slice_)
        self.assertEqual(len(slice_), 3200)  # 0.2s at 16k
        self.assertEqual(slice_.dtype, np.float32)
        self.assertTrue(np.allclose(slice_, 0.5, atol=1e-6))
        self.assertEqual(cap.source_labels, ["call audio (others)", "microphone (you)"])

        cap.close()
        self.assertFalse(fake.terminated)  # externally provided PyAudio is not terminated
        for stream in fake.streams:
            self.assertTrue(stream.stopped)
            self.assertTrue(stream.closed)
        self.assertIsNone(cap.read_slice())

    def test_no_devices_raises(self):
        fake = FakePyAudio(default_out=1, default_in=2)
        cap = audio.AudioCapture(pa=fake)
        with self.assertRaises(audio.NoAudioDevicesError):
            cap.open()
        cap.close()

    def test_silent_loopback_does_not_block_and_mic_still_flows(self):
        # WASAPI loopback delivers nothing while the output is silent.
        fake = self._capture_fake(initial_frames={10: 0})
        cap = audio.AudioCapture(pa=fake, slice_seconds=0.2)
        cap.open()
        lb_stream = fake.streams[0]  # loopback stream opened first
        self.assertEqual(lb_stream.total_frames, 0)
        for _ in range(3):
            out = cap.read_slice()
            self.assertEqual(len(out), 3200)
            # mic 0.5 mixed with loopback silence (0.0): equal loudness -> 0.25
            self.assertTrue(np.allclose(out, 0.25, atol=1e-6))

        # Playback starts: the callback delivers a slice, the loopback is heard.
        lb_stream.pump(9600)
        playing = cap.read_slice()
        self.assertTrue(np.allclose(playing, 0.5, atol=1e-6))
        # Playback stops again: back to microphone only, still flowing.
        after = cap.read_slice()
        self.assertTrue(np.allclose(after, 0.25, atol=1e-6))
        cap.close()
        self.assertTrue(lb_stream.stopped and lb_stream.closed)

    def test_partial_loopback_data_is_buffered_until_a_full_slice(self):
        fake = self._capture_fake(initial_frames={10: 0})
        cap = audio.AudioCapture(pa=fake, slice_seconds=0.2)
        cap.open()
        fake.streams[0].pump(4800)  # half a slice of call audio
        first = cap.read_slice()  # half-slice is buffered, not yet played
        self.assertTrue(np.allclose(first, 0.25, atol=1e-6))
        second = cap.read_slice()  # still no more data: flushed padded with silence
        self.assertTrue(np.allclose(second[:1600], 0.5, atol=1e-6))
        self.assertTrue(np.allclose(second[1600:], 0.25, atol=1e-6))
        third = cap.read_slice()  # nothing left: microphone only again
        self.assertTrue(np.allclose(third, 0.25, atol=1e-6))
        cap.close()

    def test_loopback_only_silent_returns_silence_without_blocking(self):
        fake = FakePyAudio(
            default_out=1,
            default_in=999,  # no microphone
            devices={1: _dev_info(1, "Speaker/HP (Realtek High Definition Audio)")},
            loopbacks=[_dev_info(10, "Speaker/HP (Realtek High Definition Audio) [Loopback]")],
            initial_frames={10: 0},
        )
        cap = audio.AudioCapture(pa=fake, slice_seconds=0.01)
        disc = cap.open()
        self.assertIsNone(disc.mic)
        self.assertEqual(cap.source_labels, ["call audio (others)"])
        for _ in range(2):
            out = cap.read_slice()
            self.assertEqual(len(out), 160)
            self.assertTrue(np.allclose(out, 0.0))
        cap.close()

    def test_drop_loopback_keeps_microphone_only(self):
        fake = self._capture_fake(initial_frames={10: 0})
        cap = audio.AudioCapture(pa=fake, slice_seconds=0.2)
        cap.open()
        self.assertTrue(cap.has_mic)
        self.assertTrue(cap.has_loopback)
        lb_stream, mic_stream = fake.streams[0], fake.streams[1]
        self.assertIn("call audio (others)", cap.source_labels)
        cap.drop_loopback()
        self.assertFalse(cap.has_loopback)
        self.assertTrue(cap.has_mic)
        self.assertTrue(lb_stream.stopped and lb_stream.closed)
        self.assertFalse(mic_stream.stopped)
        self.assertEqual(cap.source_labels, ["microphone (you)"])
        # Mixing no longer halves the mic level with loopback silence.
        for _ in range(2):
            out = cap.read_slice()
            self.assertEqual(len(out), 3200)
            self.assertTrue(np.allclose(out, 0.5, atol=1e-6))
        # Dropping again / closing is safe and idempotent.
        cap.drop_loopback()
        cap.close()
        self.assertTrue(mic_stream.stopped and mic_stream.closed)
        self.assertIsNone(cap.read_slice())

    def test_mic_only_when_no_loopback(self):
        fake = FakePyAudio(
            default_out=1,
            default_in=2,
            devices={
                1: _dev_info(1, "Some Other Output"),
                2: _dev_info(2, "USB Microphone", rate=16000, channels=1),
            },
            loopbacks=[],
            sample_values={2: 16384},
        )
        cap = audio.AudioCapture(pa=fake)
        disc = cap.open()
        self.assertIsNone(disc.loopback)
        self.assertEqual(cap.source_labels, ["microphone (you)"])
        slice_ = cap.read_slice()
        self.assertEqual(len(slice_), 3200)
        self.assertTrue(np.allclose(slice_, 0.5, atol=1e-6))
        cap.close()


# ======================================================================
# Words / corrections / suggestions
# ======================================================================
class WordsTests(unittest.TestCase):
    def test_apply_uses_corrections_and_capitalizes_approved_terms(self):
        wl = words.WordList(
            terms=["Priya", "API", "Karen"],
            corrections={"caren": "Karen"},
        )
        out = wl.apply("priya said the api is ready and caren agreed")
        self.assertEqual(out, "Priya said the API is ready and Karen agreed")

    def test_apply_only_whole_words_case_insensitive(self):
        wl = words.WordList(corrections={"cat": "Kat"})
        self.assertEqual(
            wl.apply("category cat Cat concatenate"),
            "category Kat Kat concatenate",
        )

    def test_stopwords_and_lowercase_terms_are_not_force_capitalized(self):
        wl = words.WordList(terms=["IT", "Will", "Priya", "roadmap"])
        self.assertEqual(
            wl.apply("will the it team meet priya about the roadmap"),
            "will the it team meet Priya about the roadmap",
        )

    def test_unapproved_text_is_untouched(self):
        wl = words.WordList()
        text = "priya said caren will send the api docs"
        self.assertEqual(wl.apply(text), text)

    def test_add_remove_and_duplicates(self):
        wl = words.WordList()
        self.assertTrue(wl.add_term("Priya"))
        self.assertFalse(wl.add_term("priya"))
        self.assertFalse(wl.add_term("   "))
        self.assertTrue(wl.add_term("API"))
        self.assertTrue(wl.remove_term("priya"))
        self.assertFalse(wl.remove_term("priya"))
        self.assertEqual(wl.terms, ["API"])

        self.assertTrue(wl.add_correction(" caren ", " Karen "))
        self.assertFalse(wl.add_correction("", "x"))
        self.assertEqual(wl.corrections, {"caren": "Karen"})
        self.assertTrue(wl.remove_correction("caren"))
        self.assertFalse(wl.remove_correction("caren"))

    def test_hotwords(self):
        self.assertIsNone(words.WordList().hotwords())
        self.assertEqual(words.WordList(terms=["Priya", "API"]).hotwords(), "Priya, API")

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "new" / "wordlist.json"
            wl = words.WordList(
                terms=["Priya", "API"],
                corrections={"caren": "Karen", "coventry": "Coventry"},
            )
            wl.save(path)
            self.assertTrue(path.exists())
            self.assertFalse((path.parent / (path.name + ".tmp")).exists())

            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                raw,
                {
                    "terms": ["Priya", "API"],
                    "corrections": {"caren": "Karen", "coventry": "Coventry"},
                },
            )
            loaded = words.WordList.load(path)
            self.assertEqual(loaded, wl)

    def test_load_missing_or_malformed_returns_empty(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(words.WordList.load(Path(td) / "missing.json"), words.WordList())
            bad = Path(td) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            self.assertEqual(words.WordList.load(bad), words.WordList())

    def test_load_normalizes_entries(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "wordlist.json"
            path.write_text(
                json.dumps(
                    {
                        "terms": ["  Priya ", "", "priya", "API"],
                        "corrections": {" caren ": " Karen ", "": "x", "bad": ""},
                    }
                ),
                encoding="utf-8",
            )
            wl = words.WordList.load(path)
            self.assertEqual(wl.terms, ["Priya", "API"])
            self.assertEqual(wl.corrections, {"caren": "Karen"})

    def test_suggestions(self):
        text = (
            "[10:00:01] Priya said the roadmap is ready. Priya will share the "
            "roadmap. The client from coventry agreed. caren called."
        )
        self.assertEqual(
            words.suggest_candidates(text, [], {}),
            [("Priya", 2), ("roadmap", 2)],
        )
        # Approved terms and correction keys are excluded
        self.assertEqual(
            words.suggest_candidates(text, ["Priya"], {"caren": "Karen"}),
            [("roadmap", 2)],
        )

    def test_legacy_helper_functions(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "wordlist.json"
            words.save_words(["Priya", "API"], {"caren": "Karen"}, path)
            terms, corrections = words.load_words(path)
            self.assertEqual(terms, ["Priya", "API"])
            self.assertEqual(corrections, {"caren": "Karen"})

    def test_migrate_legacy_wordlist_once(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            docs = base / "docs"
            appdata = base / "appdata"
            legacy = base / "old_wordlist.json"
            legacy.write_text(
                json.dumps({"terms": ["Priya"], "corrections": {"caren": "Karen"}}),
                encoding="utf-8",
            )
            env = {
                paths.ENV_DATA_DIR: str(docs),
                paths.ENV_APPDATA_DIR: str(appdata),
                paths.ENV_LEGACY_WORDLIST: str(legacy),
            }
            with patch.dict(os.environ, env, clear=False):
                self.assertTrue(words.migrate_legacy_wordlist())
                target = docs / "wordlist.json"
                self.assertTrue(target.exists())
                self.assertEqual(words.WordList.load(target).terms, ["Priya"])
                self.assertFalse(words.migrate_legacy_wordlist())  # already migrated


# ======================================================================
# Paths
# ======================================================================
class PathsTests(unittest.TestCase):
    def test_overrides_and_ensure_creates_folders(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            docs = base / "docs"
            appdata = base / "appdata"
            legacy = base / "old.json"
            env = {
                paths.ENV_DATA_DIR: str(docs),
                paths.ENV_APPDATA_DIR: str(appdata),
                paths.ENV_LEGACY_WORDLIST: str(legacy),
            }
            with patch.dict(os.environ, env, clear=False):
                p = paths.get_paths()
                self.assertEqual(p.documents_root, docs)
                self.assertEqual(p.transcripts_dir, docs / "Transcripts")
                self.assertEqual(p.recordings_dir, docs / "Recordings")
                self.assertEqual(p.wordlist_file, docs / "wordlist.json")
                self.assertEqual(p.appdata_root, appdata)
                self.assertEqual(p.settings_file, appdata / "settings.ini")
                self.assertEqual(p.history_db, appdata / "meetings.db")
                self.assertEqual(p.legacy_wordlist_file, legacy)

                p.ensure()
                for folder in (
                    p.documents_root,
                    p.transcripts_dir,
                    p.recordings_dir,
                    p.appdata_root,
                ):
                    self.assertTrue(folder.is_dir(), folder)

    def test_documents_directory_is_absolute(self):
        self.assertTrue(paths.documents_directory().is_absolute())


# ======================================================================
# Transcriber (with a fake Whisper model; real model checked separately)
# ======================================================================
class FakeSegment:
    def __init__(self, start: float, end: float, text: str):
        self.start = start
        self.end = end
        self.text = text


class FakeInfo:
    def __init__(self, duration: float = 10.0):
        self.duration = duration


class FakeModel:
    def __init__(self, segments=None, duration: float = 10.0):
        self._segments = list(segments or [])
        self._duration = duration
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return iter(self._segments), FakeInfo(self._duration)


def _write_test_wav(path: Path, samples: np.ndarray | None = None) -> Path:
    """Write a real 16 kHz mono 16-bit WAV so decoding can be exercised."""
    if samples is None:
        samples = np.zeros(1600, dtype=np.float32)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm.tobytes())
    return path


class TranscriberTests(unittest.TestCase):
    def _with_fake(self, segments, duration: float = 10.0):
        tr = transcriber.Transcriber()
        fake = FakeModel(segments, duration)
        tr._model = fake
        return tr, fake

    def test_empty_audio_returns_empty_and_not_loaded_raises(self):
        tr = transcriber.Transcriber()
        self.assertEqual(tr.transcribe_chunk(np.zeros(0, dtype=np.float32)), [])
        with self.assertRaises(transcriber.ModelNotLoadedError):
            tr.transcribe_chunk(np.ones(1600, dtype=np.float32))

    def test_missing_recording_raises_file_not_found(self):
        tr = transcriber.Transcriber()
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "nope.wav"
            with self.assertRaises(FileNotFoundError):
                tr.transcribe_second_pass(missing)

    def test_second_pass_requires_loaded_model(self):
        tr = transcriber.Transcriber()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.wav"
            path.write_bytes(b"RIFF")
            with self.assertRaises(transcriber.ModelNotLoadedError):
                tr.transcribe_second_pass(path)

    def test_transcribe_chunk_applies_words_and_passes_hotwords(self):
        tr, fake = self._with_fake(
            [
                FakeSegment(0.0, 1.0, " priya said the api is caren "),
                FakeSegment(1.0, 1.5, "   "),
                FakeSegment(1.5, 2.0, "ok"),
            ]
        )
        wl = words.WordList(terms=["Priya", "API"], corrections={"caren": "Karen"})
        audio_in = np.ones(1600, dtype=np.float32)
        lines = tr.transcribe_chunk(audio_in, wl)
        self.assertEqual(lines, ["Priya said the API is Karen", "ok"])
        self.assertEqual(len(fake.calls), 1)
        passed_audio, kwargs = fake.calls[0]
        self.assertIs(passed_audio, audio_in)
        self.assertEqual(kwargs["language"], "en")
        self.assertTrue(kwargs["vad_filter"])
        self.assertEqual(kwargs["hotwords"], "Priya, API")
        # Live captions use the fast path; Second Pass stays accurate.
        self.assertEqual(kwargs["beam_size"], transcriber.LIVE_BEAM_SIZE)
        self.assertEqual(kwargs["beam_size"], 1)
        self.assertIs(kwargs["condition_on_previous_text"], False)
        self.assertEqual(kwargs["temperature"], 0.0)

    def test_transcribe_chunk_without_words_sends_no_hotwords(self):
        tr, fake = self._with_fake([FakeSegment(0.0, 1.0, " hello ")])
        self.assertEqual(tr.transcribe_chunk(np.ones(10, dtype=np.float32)), ["hello"])
        self.assertIsNone(fake.calls[0][1]["hotwords"])

    def test_second_pass_progress_and_segments(self):
        tr, fake = self._with_fake(
            [
                FakeSegment(0.0, 2.0, " priya joined "),
                FakeSegment(2.0, 5.0, " caren left "),
            ],
            duration=10.0,
        )
        wl = words.WordList(terms=["Priya"], corrections={"caren": "Karen"})
        progress = []
        with tempfile.TemporaryDirectory() as td:
            path = _write_test_wav(Path(td) / "meeting.wav", np.full(3200, 0.25))
            result = tr.transcribe_second_pass(
                path, wl, on_progress=progress.append
            )

        self.assertEqual(
            [(s.start, s.end, s.text) for s in result],
            [(0.0, 2.0, "Priya joined"), (2.0, 5.0, "Karen left")],
        )
        self.assertEqual(progress, [20, 50, 100])
        passed_audio, kwargs = fake.calls[0]
        self.assertIsInstance(passed_audio, np.ndarray)
        self.assertEqual(passed_audio.dtype, np.float32)
        self.assertEqual(len(passed_audio), 3200)
        self.assertAlmostEqual(float(passed_audio[0]), 0.25, places=3)
        self.assertEqual(kwargs["beam_size"], 5)
        self.assertTrue(kwargs["condition_on_previous_text"])
        self.assertTrue(kwargs["vad_filter"])
        self.assertEqual(kwargs["hotwords"], "Priya")

    def test_second_pass_cancel_before_start(self):
        tr, fake = self._with_fake([FakeSegment(0.0, 1.0, "hello")])
        event = threading.Event()
        event.set()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "meeting.wav"
            path.write_bytes(b"RIFF")
            with self.assertRaises(transcriber.SecondPassCancelled):
                tr.transcribe_second_pass(path, cancel_event=event)
        self.assertEqual(fake.calls, [])

    def test_second_pass_cancel_mid_run(self):
        event = threading.Event()

        class CancellingModel(FakeModel):
            def transcribe(self, audio, **kwargs):
                self.calls.append((audio, kwargs))

                def gen():
                    yield FakeSegment(0.0, 1.0, "first")
                    event.set()
                    yield FakeSegment(1.0, 2.0, "second")

                return gen(), FakeInfo(10.0)

        tr = transcriber.Transcriber()
        fake = CancellingModel()
        tr._model = fake
        progress = []
        with tempfile.TemporaryDirectory() as td:
            path = _write_test_wav(Path(td) / "meeting.wav")
            with self.assertRaises(transcriber.SecondPassCancelled):
                tr.transcribe_second_pass(
                    path, cancel_event=event, on_progress=progress.append
                )
        self.assertEqual(progress, [10])

    def test_decode_audio_file_reads_wav_samples(self):
        with tempfile.TemporaryDirectory() as td:
            tone = 0.4 * np.sin(
                2 * np.pi * 440 * np.arange(16000, dtype=np.float32) / 16000
            ).astype(np.float32)
            path = _write_test_wav(Path(td) / "tone.wav", tone)
            decoded = transcriber.decode_audio_file(path)
            self.assertEqual(decoded.dtype, np.float32)
            self.assertEqual(len(decoded), 16000)
            self.assertAlmostEqual(float(np.abs(decoded).max()), 0.4, places=2)

    def test_decode_audio_file_rejects_missing_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                transcriber.decode_audio_file(Path(td) / "missing.wav")
            bad = Path(td) / "bad.wav"
            bad.write_bytes(b"not really audio")
            with self.assertRaises(ValueError):
                transcriber.decode_audio_file(bad)

    def test_format_transcript(self):
        start = 1700000000.0
        segs = [transcriber.TranscriptSegment(65.0, 66.0, "Hello")]
        expected_ts = time.strftime("%H:%M:%S", time.localtime(start + 65.0))
        self.assertEqual(
            transcriber.format_transcript(segs, start_wall=start),
            f"[{expected_ts}] Hello",
        )

    def test_cpu_threads_use_physical_cores_and_fall_back(self):
        real_count = transcriber.physical_core_count()
        if real_count is not None:
            self.assertGreaterEqual(real_count, 1)
        with patch.object(transcriber, "physical_core_count", return_value=2), patch.object(
            transcriber.os, "cpu_count", return_value=4
        ):
            self.assertEqual(transcriber.default_cpu_threads(), 2)
        # Unknown physical topology: half the logical processors (never 0).
        with patch.object(transcriber, "physical_core_count", return_value=None), patch.object(
            transcriber.os, "cpu_count", return_value=4
        ):
            self.assertEqual(transcriber.default_cpu_threads(), 2)
        with patch.object(transcriber, "physical_core_count", return_value=None), patch.object(
            transcriber.os, "cpu_count", return_value=1
        ):
            self.assertEqual(transcriber.default_cpu_threads(), 1)
        # Reported cores never exceed logical processors.
        with patch.object(transcriber, "physical_core_count", return_value=8), patch.object(
            transcriber.os, "cpu_count", return_value=4
        ):
            self.assertEqual(transcriber.default_cpu_threads(), 4)

    def test_load_passes_cpu_threads_and_offline_flags(self):
        captured: list[tuple[str, dict]] = []

        class FakeWhisperModel:
            def __init__(self, source, **kwargs):
                captured.append((source, kwargs))

        with patch.object(transcriber, "WhisperModel", FakeWhisperModel):
            tr = transcriber.Transcriber(cpu_threads=2)
            tr.load()
            tr.load()  # idempotent: no duplicate model loads
        self.assertEqual(
            [source for source, _kwargs in captured],
            [transcriber.MODEL_SIZE, transcriber.LIVE_MODEL_SIZE],
        )
        for _source, kwargs in captured:
            self.assertEqual(kwargs["device"], "cpu")
            self.assertEqual(kwargs["compute_type"], "int8")
            self.assertEqual(kwargs["cpu_threads"], 2)
            self.assertTrue(kwargs["local_files_only"])
        self.assertTrue(tr.is_loaded)
        self.assertTrue(tr.fast_live_available)
        self.assertTrue(tr.fast_live_active)
        self.assertEqual(tr.live_model_name, transcriber.LIVE_MODEL_SIZE)
        self.assertIsNone(tr.fast_live_error)

        with patch.object(transcriber, "WhisperModel", FakeWhisperModel):
            auto = transcriber.Transcriber()
            self.assertEqual(auto.cpu_threads, transcriber.default_cpu_threads())
            self.assertGreaterEqual(auto.cpu_threads, 1)

    def test_missing_tiny_live_model_falls_back_to_base_en(self):
        calls: list[str] = []

        class FakeWhisperModel:
            def __init__(self, source, **kwargs):
                calls.append(source)
                if source == transcriber.LIVE_MODEL_SIZE:
                    raise RuntimeError("tiny.en is not cached locally")

        with patch.object(transcriber, "WhisperModel", FakeWhisperModel):
            tr = transcriber.Transcriber(cpu_threads=2, fast_live=True)
            tr.load()
        self.assertEqual(
            calls, [transcriber.MODEL_SIZE, transcriber.LIVE_MODEL_SIZE]
        )
        self.assertTrue(tr.is_loaded)
        self.assertFalse(tr.fast_live_available)
        self.assertFalse(tr.fast_live_active)
        self.assertEqual(tr.live_model_name, transcriber.MODEL_SIZE)
        self.assertIn("tiny.en is not cached", tr.fast_live_error or "")
        # The toggle cannot select a model that is not present.
        tr.set_fast_live(True)
        self.assertFalse(tr.fast_live_active)
        self.assertEqual(tr.live_model_name, transcriber.MODEL_SIZE)

    def test_live_captions_use_tiny_and_second_pass_uses_base(self):
        tr = transcriber.Transcriber()
        base = FakeModel([FakeSegment(0.0, 1.0, "base text")], duration=4.0)
        tiny = FakeModel([FakeSegment(0.0, 1.0, "tiny text")])
        tr._model = base
        tr._live_model = tiny
        tr._live_load_attempted = True

        self.assertTrue(tr.fast_live_active)
        self.assertEqual(tr.live_model_name, transcriber.LIVE_MODEL_SIZE)
        audio_in = np.ones(1600, dtype=np.float32)
        self.assertEqual(tr.transcribe_chunk(audio_in), ["tiny text"])
        self.assertEqual(len(tiny.calls), 1)
        self.assertEqual(tiny.calls[0][0] is audio_in, True)
        self.assertEqual(tiny.calls[0][1]["beam_size"], 1)
        self.assertEqual(base.calls, [])

        # Switching fast live off uses base.en for live captions again.
        tr.set_fast_live(False)
        self.assertFalse(tr.fast_live_active)
        self.assertEqual(tr.live_model_name, transcriber.MODEL_SIZE)
        self.assertEqual(tr.transcribe_chunk(audio_in), ["base text"])
        self.assertEqual(len(base.calls), 1)
        self.assertEqual(len(tiny.calls), 1)

        # Second Pass always uses the accurate base.en model, even with tiny on.
        tr.set_fast_live(True)
        with tempfile.TemporaryDirectory() as td:
            path = _write_test_wav(Path(td) / "meeting.wav", np.full(3200, 0.25))
            result = tr.transcribe_second_pass(path)
        self.assertEqual([seg.text for seg in result], ["base text"])
        self.assertEqual(len(base.calls), 2)
        self.assertEqual(
            base.calls[1][1]["beam_size"], transcriber.SECOND_PASS_BEAM_SIZE
        )
        self.assertTrue(base.calls[1][1]["condition_on_previous_text"])
        self.assertEqual(len(tiny.calls), 1)

        # The constructor flag is respected before loading.
        self.assertFalse(transcriber.Transcriber(fast_live=False).fast_live)

    def test_default_beam_size_is_reserved_for_second_pass(self):
        self.assertEqual(transcriber.LIVE_BEAM_SIZE, 1)
        self.assertIs(transcriber.LIVE_CONDITION_ON_PREVIOUS_TEXT, False)
        self.assertEqual(transcriber.LIVE_TEMPERATURE, 0.0)
        self.assertEqual(transcriber.SECOND_PASS_BEAM_SIZE, 5)
        self.assertEqual(transcriber.MODEL_SIZE, "base.en")
        self.assertEqual(transcriber.LIVE_MODEL_SIZE, "tiny.en")

    def test_missing_model_path_raises(self):
        with tempfile.TemporaryDirectory() as td:
            tr = transcriber.Transcriber(model_path=Path(td) / "missing_model")
            with self.assertRaises(FileNotFoundError):
                tr.load()
            self.assertFalse(tr.is_loaded)


if __name__ == "__main__":
    unittest.main()
