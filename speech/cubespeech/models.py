"""Model wrappers: Parakeet-TDT (STT), Kokoro (TTS), Silero (VAD).

All three are loaded once at startup. Inference is blocking, so the server calls
these through `asyncio.to_thread`; a lock per model keeps GPU calls serialised.
"""
from __future__ import annotations

import io
import logging
import os
import threading
import time

import numpy as np
import soundfile as sf
import torch

log = logging.getLogger("cubespeech")

STT_RATE = 16_000   # Parakeet and Silero both expect 16 kHz mono
TTS_RATE = 24_000   # Kokoro output rate


def _device(env: str, default: str, need_gb: float = 0.0) -> str:
    """Resolve a device setting. "auto" picks cuda only if `need_gb` of VRAM is free
    (the local llama server usually holds most of the card)."""
    dev = os.environ.get(env, default)
    if dev == "auto":
        if torch.cuda.is_available():
            free = torch.cuda.mem_get_info()[0] / 1e9
            if free >= need_gb:
                return "cuda"
            log.info("%s=auto: only %.1f GB VRAM free (need %.1f), using cpu", env, free, need_gb)
        return "cpu"
    if dev.startswith("cuda") and not torch.cuda.is_available():
        log.warning("%s=%s but CUDA is unavailable; using cpu", env, dev)
        return "cpu"
    return dev


class STT:
    """nvidia/parakeet-tdt-0.6b-v2 (English). fp16 on GPU (about 1.5 GB) when there is room,
    otherwise fp32 on CPU."""

    def __init__(self, model_name: str | None = None):
        import nemo.collections.asr as nemo_asr

        name = model_name or os.environ.get("CUBESPEECH_STT_MODEL", "nvidia/parakeet-tdt-0.6b-v2")
        self.name = name
        self.device = _device("CUBESPEECH_STT_DEVICE", "auto", need_gb=2.5)
        t = time.perf_counter()
        model = nemo_asr.models.ASRModel.from_pretrained(name, map_location="cpu")
        model.eval()
        if self.device.startswith("cuda"):
            model = model.half()
        self.model = model.to(self.device)
        # Greedy batch decoding is the fast path for RNNT; no CUDA graphs so the
        # first calls don't spike memory next to the llama server.
        try:
            from omegaconf import open_dict
            cfg = self.model.cfg.decoding
            with open_dict(cfg):
                cfg.strategy = "greedy_batch"
                cfg.greedy.use_cuda_graph_decoder = False
            self.model.change_decoding_strategy(cfg)
        except Exception:
            log.exception("could not adjust decoding strategy; using model default")
        self.lock = threading.Lock()
        log.info("STT %s ready on %s in %.1fs", name, self.device, time.perf_counter() - t)

    def transcribe(self, audio: np.ndarray) -> str:
        """audio: float32 mono 16 kHz in [-1, 1]."""
        if audio.size < STT_RATE // 10:  # < 100 ms, nothing useful
            return ""
        with self.lock, torch.inference_mode():
            out = self.model.transcribe([audio.astype(np.float32)], batch_size=1, verbose=False)
        # NeMo returns list[str], list[Hypothesis], or (best, all) depending on version
        if isinstance(out, tuple):
            out = out[0]
        first = out[0] if out else ""
        return (getattr(first, "text", first) or "").strip()


class TTS:
    """hexgrad/Kokoro-82M. Small enough to run on CPU in real time; on the GPU a coach line
    takes a few hundredths of a second."""

    name = "hexgrad/Kokoro-82M"
    rate = TTS_RATE

    def __init__(self):
        from kokoro import KPipeline

        self.device = _device("CUBESPEECH_TTS_DEVICE", "auto", need_gb=1.0)
        self.voice = os.environ.get("CUBESPEECH_VOICE", "af_heart")
        self.speed = float(os.environ.get("CUBESPEECH_SPEED", "1.0"))
        t = time.perf_counter()
        self.pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=self.device)
        self.lock = threading.Lock()
        self.synthesize("Ready.")  # warm up: loads the voice pack and G2P
        log.info("TTS Kokoro ready on %s in %.1fs", self.device, time.perf_counter() - t)

    def synthesize(self, text: str, voice: str | None = None, speed: float | None = None) -> np.ndarray:
        chunks = []
        with self.lock, torch.inference_mode():
            for result in self.pipeline(text, voice=voice or self.voice, speed=speed or self.speed):
                audio = result.audio if hasattr(result, "audio") else result[2]
                if audio is not None:
                    chunks.append(audio.detach().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def synthesize_wav(self, text: str, voice: str | None = None, speed: float | None = None) -> bytes:
        return self.encode(self.synthesize(text, voice, speed), "wav")

    def encode(self, audio: np.ndarray, fmt: str = "wav") -> bytes:
        """float32 24 kHz mono -> a complete WAV or MP3 file."""
        buf = io.BytesIO()
        if fmt == "mp3":
            sf.write(buf, audio, self.rate, format="MP3")
        else:
            sf.write(buf, audio, self.rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()


class Segmenter:
    """Splits a live 16 kHz PCM16 stream into utterances using Silero VAD.

    Silero is stateful (it carries RNN state between frames), so every stream
    gets its own tiny model instance. Feed bytes with `feed()`; it returns a list of
    ("start", None) / ("end", float32 audio) events.
    """

    FRAME = 512  # samples per Silero call at 16 kHz (32 ms)

    def __init__(self, threshold: float = 0.5, min_silence_ms: int = 700,
                 min_speech_ms: int = 250, preroll_ms: int = 300, max_utterance_s: float = 30.0):
        from silero_vad import load_silero_vad

        self.model = load_silero_vad()
        self.on, self.off = threshold, max(threshold - 0.15, 0.05)
        ms = lambda v: max(1, int(v * STT_RATE / 1000 / self.FRAME))  # noqa: E731
        self.min_silence, self.min_speech = ms(min_silence_ms), ms(min_speech_ms)
        self.preroll_frames, self.max_frames = ms(preroll_ms), ms(max_utterance_s * 1000)
        self.pending = np.zeros(0, dtype=np.float32)
        self.preroll: list[np.ndarray] = []
        self.frames: list[np.ndarray] = []
        self.speaking = False
        self.voiced = 0       # consecutive voiced frames while idle
        self.silence = 0      # consecutive silent frames while speaking
        self.speech_frames = 0

    def current(self) -> np.ndarray | None:
        """The utterance so far while someone is speaking (for partial transcripts)."""
        return np.concatenate(self.frames) if self.speaking and self.frames else None

    def reset(self):
        self.model.reset_states()
        self.pending = np.zeros(0, dtype=np.float32)
        self.preroll, self.frames = [], []
        self.speaking, self.voiced, self.silence, self.speech_frames = False, 0, 0, 0

    def feed(self, pcm: bytes) -> list[tuple[str, np.ndarray | None]]:
        self.pending = np.concatenate([self.pending, pcm16_to_float(pcm)])
        events = []
        while self.pending.size >= self.FRAME:
            frame, self.pending = self.pending[: self.FRAME], self.pending[self.FRAME:]
            with torch.inference_mode():
                p = float(self.model(torch.from_numpy(frame), STT_RATE))
            ev = self._step(frame, p)
            if ev:
                events.append(ev)
        return events

    def _step(self, frame: np.ndarray, p: float):
        if not self.speaking:
            self.preroll.append(frame)
            if len(self.preroll) > self.preroll_frames:
                self.preroll.pop(0)
            self.voiced = self.voiced + 1 if p >= self.on else 0
            if self.voiced >= 2:
                self.speaking, self.frames = True, list(self.preroll)
                self.preroll, self.silence, self.speech_frames = [], 0, self.voiced
                return ("start", None)
            return None
        self.frames.append(frame)
        if p < self.off:
            self.silence += 1
        else:
            self.silence = 0
            self.speech_frames += 1
        if self.silence >= self.min_silence or len(self.frames) >= self.max_frames:
            audio = np.concatenate(self.frames)
            enough = self.speech_frames >= self.min_speech
            self.frames, self.speaking, self.voiced = [], False, 0
            self.model.reset_states()
            return ("end", audio if enough else None)
        return None


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
