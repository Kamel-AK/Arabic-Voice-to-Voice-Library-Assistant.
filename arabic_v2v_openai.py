"""
Arabic voice-to-voice MVP using OpenAI online STT/TTS.

Expected services and packages:
  - Ollama running locally with an 8B 4-bit Llama 3.1 model pulled.
  - OpenAI API key in OPENAI_API_KEY.
  - pip install requests av ollama sounddevice numpy rich psutil torch silero-vad websockets
  - pip install arabic-reshaper python-bidi

Run:
  $env:OPENAI_API_KEY="your_key_here"
  python arabic_v2v_openai.py
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import difflib
import io
import json
import os
import pickle
import queue
import re
import signal
import threading
import time
import unicodedata
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Deque, Dict, Iterable, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import requests
import sounddevice as sd
from ollama import Client
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

try:
    import psutil
except Exception:  # pragma: no cover - dependency diagnostic path
    psutil = None

try:
    import torch
except Exception:  # pragma: no cover - dependency diagnostic path
    torch = None

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except Exception:  # pragma: no cover - optional display nicety
    arabic_reshaper = None
    get_display = None

try:
    import websockets
except Exception:  # pragma: no cover - dependency diagnostic path
    websockets = None


REALTIME_STT_MODES = {"realtime_stt", "realtime_transcription"}


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except (TypeError, ValueError):
        return default


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except (TypeError, ValueError):
        return default


def env_str(name: str, default: str, allowed: Optional[Iterable[str]] = None) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    if not value:
        return default
    if allowed is not None:
        allowed_values = set(allowed)
        if value not in allowed_values:
            return default
    return value


@dataclass(frozen=True)
class Config:
    low_latency: bool = False
    sample_rate: int = 16_000
    channels: int = 1
    audio_block_size: int = 512
    input_device: Optional[str] = None
    output_device: Optional[str] = None
    playback_gain: float = 0.75
    playback_peak_limit: float = 0.92
    playback_fade_ms: float = 6.0

    vad_threshold: float = 0.50
    vad_min_silence_ms: int = 250
    vad_speech_pad_ms: int = 40
    max_turn_seconds: float = 8.0
    pre_roll_seconds: float = 0.20

    openai_api_key: Optional[str] = None
    openai_api_base: str = "https://api.openai.com"
    openai_timeout_seconds: float = 45.0
    openai_connect_timeout_seconds: float = 10.0
    openai_read_timeout_seconds: float = 45.0
    openai_disable_proxies: bool = False
    openai_stt_model: str = "gpt-4o-transcribe"
    openai_stt_language_code: str = "ar"
    openai_stt_prompt: str = ""
    openai_stt_temperature: float = 0.0
    openai_realtime_model: str = "gpt-realtime"
    realtime_input_sample_rate: int = 24_000
    network_mode: str = "standard"
    network_debug: bool = False
    vpn_hint_enabled: bool = True

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1-8b-custom"
    ollama_keep_alive: int = -1
    ollama_num_ctx: int = 2048
    ollama_num_predict: int = 95
    ollama_temperature: float = 0.15
    ollama_top_p: float = 0.85
    ollama_repeat_penalty: float = 1.08

    tts_enabled: bool = True
    openai_tts_voice: str = "marin"
    openai_tts_model: str = "gpt-4o-mini-tts"
    openai_tts_response_format: str = "wav"
    openai_tts_instructions: str = (
        "Speak Arabic in a natural human conversational style. "
        "Use warm tone, gentle emotion, realistic intonation, and short natural pauses. "
        "Do not sound robotic, rushed, overdramatic, or like reading a script."
    )
    tts_language_id: str = "ar"
    tts_max_chars: int = 260
    tts_min_chunk_chars: int = 45

    max_history_messages: int = 8
    rag_enabled: bool = True
    rag_index_file: str = "books.faiss"
    rag_metadata_file: str = "books_metadata.pkl"
    rag_top_k: int = 3
    rag_min_score: float = 0.30
    rag_summary_chars: int = 180
    rag_title_match_threshold: float = 0.72
    system_instructions_file: str = "lm_instructions.md"
    dashboard_refresh_hz: float = 4.0
    barge_in_enabled: bool = False
    realtime_vad_threshold: float = 0.5
    realtime_silence_duration_ms: int = 250
    realtime_prefix_padding_ms: int = 150

    system_prompt: str = (
        "أنت مساعد صوتي عربي سريع جدا. أجب في جملة أو جملتين فقط. لا تشرح إلا إذا طلب المستخدم. "
        "استخدم لغة عربية واضحة ومختصرة، بلا Markdown."
    )
    warmup_user_text: str = "قل كلمة واحدة: جاهز."
    warmup_tts_text: str = "مرحبا، أنا جاهز."

    @classmethod
    def from_env(cls) -> "Config":
        low_latency = env_bool("V2V_LOW_LATENCY", cls.low_latency)
        system_instructions_file = os.getenv(
            "V2V_SYSTEM_INSTRUCTIONS_FILE",
            cls.system_instructions_file,
        )

        audio_block_size = 256 if low_latency else cls.audio_block_size
        vad_min_silence_ms = 150 if low_latency else cls.vad_min_silence_ms
        vad_speech_pad_ms = 20 if low_latency else cls.vad_speech_pad_ms
        pre_roll_seconds = 0.10 if low_latency else cls.pre_roll_seconds
        ollama_num_ctx = 1024 if low_latency else cls.ollama_num_ctx
        ollama_num_predict = 70 if low_latency else cls.ollama_num_predict
        max_history_messages = 4 if low_latency else cls.max_history_messages
        tts_min_chunk_chars = 25 if low_latency else cls.tts_min_chunk_chars
        tts_max_chars = 180 if low_latency else cls.tts_max_chars
        dashboard_refresh_hz = 2.0 if low_latency else cls.dashboard_refresh_hz

        return cls(
            low_latency=low_latency,
            audio_block_size=max(128, env_int("V2V_AUDIO_BLOCK_SIZE", audio_block_size)),
            input_device=os.getenv("V2V_INPUT_DEVICE") or None,
            output_device=os.getenv("V2V_OUTPUT_DEVICE") or None,
            playback_gain=env_float("V2V_PLAYBACK_GAIN", cls.playback_gain),
            playback_peak_limit=env_float("V2V_PLAYBACK_PEAK_LIMIT", cls.playback_peak_limit),
            playback_fade_ms=env_float("V2V_PLAYBACK_FADE_MS", cls.playback_fade_ms),
            vad_min_silence_ms=max(50, env_int("V2V_VAD_MIN_SILENCE_MS", vad_min_silence_ms)),
            vad_speech_pad_ms=max(0, env_int("V2V_VAD_SPEECH_PAD_MS", vad_speech_pad_ms)),
            pre_roll_seconds=max(0.0, env_float("V2V_PRE_ROLL_SECONDS", pre_roll_seconds)),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_api_base=os.getenv("OPENAI_API_BASE", cls.openai_api_base),
            openai_connect_timeout_seconds=max(
                0.1,
                env_float("OPENAI_CONNECT_TIMEOUT_SECONDS", cls.openai_connect_timeout_seconds),
            ),
            openai_read_timeout_seconds=max(
                1.0,
                env_float("OPENAI_READ_TIMEOUT_SECONDS", cls.openai_read_timeout_seconds),
            ),
            openai_disable_proxies=env_bool("OPENAI_DISABLE_PROXIES", cls.openai_disable_proxies),
            openai_stt_model=os.getenv("OPENAI_STT_MODEL", cls.openai_stt_model),
            openai_stt_language_code=os.getenv(
                "OPENAI_STT_LANGUAGE_CODE",
                cls.openai_stt_language_code,
            ),
            openai_stt_prompt=os.getenv("OPENAI_STT_PROMPT", cls.openai_stt_prompt),
            openai_stt_temperature=min(
                1.0,
                max(0.0, env_float("OPENAI_STT_TEMPERATURE", cls.openai_stt_temperature)),
            ),
            network_mode=env_str(
                "V2V_NETWORK_MODE",
                cls.network_mode,
                {
                    "standard",
                    "streaming_tts",
                    "streaming_stt",
                    "realtime_stt",
                    "realtime_transcription",
                },
            ),
            openai_realtime_model=os.getenv("OPENAI_REALTIME_MODEL", cls.openai_realtime_model),
            realtime_input_sample_rate=max(
                8_000,
                env_int("V2V_REALTIME_INPUT_SAMPLE_RATE", cls.realtime_input_sample_rate),
            ),
            network_debug=env_bool("V2V_NETWORK_DEBUG", cls.network_debug),
            vpn_hint_enabled=env_bool("V2V_VPN_HINT_ENABLED", cls.vpn_hint_enabled),
            openai_tts_voice=os.getenv("OPENAI_TTS_VOICE", cls.openai_tts_voice),
            openai_tts_model=os.getenv("OPENAI_TTS_MODEL", cls.openai_tts_model),
            openai_tts_response_format=os.getenv(
                "OPENAI_TTS_RESPONSE_FORMAT",
                cls.openai_tts_response_format,
            ),
            openai_tts_instructions=os.getenv(
                "OPENAI_TTS_INSTRUCTIONS",
                cls.openai_tts_instructions,
            ),
            ollama_host=os.getenv("OLLAMA_HOST", cls.ollama_host),
            ollama_model=os.getenv("OLLAMA_MODEL", cls.ollama_model),
            ollama_num_ctx=max(256, env_int("V2V_OLLAMA_NUM_CTX", ollama_num_ctx)),
            ollama_num_predict=max(16, env_int("V2V_OLLAMA_NUM_PREDICT", ollama_num_predict)),
            tts_enabled=env_bool("V2V_TTS_ENABLED", cls.tts_enabled),
            tts_max_chars=max(40, env_int("V2V_TTS_MAX_CHARS", tts_max_chars)),
            tts_min_chunk_chars=max(10, env_int("V2V_TTS_MIN_CHUNK_CHARS", tts_min_chunk_chars)),
            max_history_messages=max(0, env_int("V2V_MAX_HISTORY_MESSAGES", max_history_messages)),
            rag_enabled=env_bool("V2V_RAG_ENABLED", cls.rag_enabled),
            rag_index_file=os.getenv("V2V_RAG_INDEX_FILE", cls.rag_index_file),
            rag_metadata_file=os.getenv("V2V_RAG_METADATA_FILE", cls.rag_metadata_file),
            rag_top_k=max(1, env_int("V2V_RAG_TOP_K", cls.rag_top_k)),
            rag_min_score=env_float("V2V_RAG_MIN_SCORE", cls.rag_min_score),
            rag_summary_chars=max(80, env_int("V2V_RAG_SUMMARY_CHARS", cls.rag_summary_chars)),
            rag_title_match_threshold=env_float(
                "V2V_RAG_TITLE_MATCH_THRESHOLD",
                cls.rag_title_match_threshold,
            ),
            system_instructions_file=system_instructions_file,
            system_prompt=cls._load_system_prompt(system_instructions_file, cls.system_prompt),
            dashboard_refresh_hz=max(0.5, env_float("V2V_DASHBOARD_REFRESH_HZ", dashboard_refresh_hz)),
            barge_in_enabled=env_bool("V2V_BARGE_IN_ENABLED", cls.barge_in_enabled),
            realtime_vad_threshold=env_float("V2V_REALTIME_VAD_THRESHOLD", cls.realtime_vad_threshold),
            realtime_silence_duration_ms=max(
                50,
                env_int("V2V_REALTIME_SILENCE_DURATION_MS", cls.realtime_silence_duration_ms),
            ),
            realtime_prefix_padding_ms=max(
                0,
                env_int("V2V_REALTIME_PREFIX_PADDING_MS", cls.realtime_prefix_padding_ms),
            ),
        )

    @staticmethod
    def _load_system_prompt(path_value: str, fallback: str) -> str:
        path = Path(path_value)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            return fallback
        return text or fallback


@dataclass
class TurnMetrics:
    state: str = "STARTING"
    t_stt: Optional[float] = None
    t_stt_http: Optional[float] = None
    t_turn_detect_to_stt_start: Optional[float] = None
    t_first_token: Optional[float] = None
    t_audio_gen: Optional[float] = None
    t_tts_http: Optional[float] = None
    t_tts_first_byte: Optional[float] = None
    t_total_to_first_audio: Optional[float] = None
    tts_chunks: int = 0
    last_user_text: str = ""
    last_assistant_text: str = ""


@dataclass
class BookMatch:
    book: Dict[str, Any]
    score: float


def display_arabic(text: str) -> str:
    if not text or arabic_reshaper is None or get_display is None:
        return text
    try:
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def clean_for_tts(text: str, max_chars: int) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"[*_#>\[\]()]|https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    trimmed = text[:max_chars].rstrip()
    last_space = trimmed.rfind(" ")
    if last_space > 40:
        trimmed = trimmed[:last_space]
    return trimmed.rstrip("،,;:") + "."


def friendly_service_error(exc: BaseException) -> str:
    message = str(exc)
    if "OpenAI HTTP 401" in message:
        return "OpenAI rejected the API key. Check OPENAI_API_KEY or create a new key."
    if "OpenAI HTTP 429" in message:
        return "OpenAI rate limit or quota error. Check your project billing, limits, or retry later."
    return message


def float_audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    audio_i16 = (audio * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_i16.tobytes())
    return buf.getvalue()


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.squeeze(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype("<i2").tobytes()


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.squeeze(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    if audio.size == 0 or src_rate == dst_rate:
        return np.ascontiguousarray(audio, dtype=np.float32)

    duration = audio.size / float(src_rate)
    dst_size = max(1, int(round(duration * dst_rate)))
    src_positions = np.linspace(0.0, audio.size - 1, num=audio.size, dtype=np.float32)
    dst_positions = np.linspace(0.0, audio.size - 1, num=dst_size, dtype=np.float32)
    resampled = np.interp(dst_positions, src_positions, audio).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def audio_chunk_to_realtime_base64(audio: np.ndarray, src_rate: int, target_rate: int) -> str:
    resampled = resample_linear(audio, src_rate, target_rate)
    pcm = float32_to_pcm16_bytes(resampled)
    return base64.b64encode(pcm).decode("ascii")


def prepare_playback_audio(audio: np.ndarray, gain: float = 1.0, peak_limit: float = 0.92) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.squeeze(audio)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if audio.size == 0:
        return audio

    audio = audio - float(np.mean(audio))
    audio = audio * float(gain)
    peak = float(np.max(np.abs(audio)))
    if peak > peak_limit > 0:
        audio = audio * (peak_limit / peak)
    return np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)


def apply_edge_fade(audio: np.ndarray, sample_rate: int, fade_ms: float) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).copy()
    fade_samples = int(sample_rate * fade_ms / 1000.0)
    fade_samples = min(fade_samples, audio.size // 4)
    if fade_samples <= 1:
        return audio
    fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    audio[:fade_samples] *= fade_in
    audio[-fade_samples:] *= fade_out
    return np.ascontiguousarray(audio, dtype=np.float32)


def decode_wav_bytes_to_float32(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        audio = signed.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return prepare_playback_audio(audio), sample_rate


def decode_audio_bytes_to_float32(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return decode_wav_bytes_to_float32(audio_bytes)

    import av

    chunks: List[np.ndarray] = []
    sample_rate = 24_000
    with av.open(io.BytesIO(audio_bytes), mode="r") as container:
        for frame in container.decode(audio=0):
            sample_rate = int(frame.sample_rate or sample_rate)
            data = frame.to_ndarray()
            if data.ndim == 2:
                channel_axis = 0 if data.shape[0] <= data.shape[1] else 1
                data = data.mean(axis=channel_axis)
            if np.issubdtype(data.dtype, np.integer):
                max_value = float(np.iinfo(data.dtype).max)
                data = data.astype(np.float32) / max_value
            else:
                data = data.astype(np.float32)
            chunks.append(data)

    if not chunks:
        return np.zeros(0, dtype=np.float32), sample_rate
    return prepare_playback_audio(np.concatenate(chunks)), sample_rate


def pcm16_bytes_to_float32(audio_bytes: bytes) -> np.ndarray:
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32)
    audio = np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32) / 32768.0
    return np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)


class TerminalDashboard:
    def __init__(
        self,
        config: Config,
        event_bus: Optional[Any] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.config = config
        self.event_bus = event_bus
        self.event_callback = event_callback
        self.console = Console()
        self.metrics = TurnMetrics()
        self.logs: Deque[Tuple[str, str]] = deque(maxlen=12)
        self._lock = threading.Lock()
        self._live: Optional[Live] = None
        self._running = False

    def set_state(self, state: str) -> None:
        with self._lock:
            self.metrics.state = state
        self._publish_event({"type": "state", "state": state})
        self._publish_event({"type": "face", "mode": self._face_mode_for_state(state)})

    def set_metric(self, **kwargs: Any) -> None:
        transcript_changed = False
        assistant_changed = False
        transcript = ""
        assistant_text = ""
        with self._lock:
            for key, value in kwargs.items():
                if key == "last_user_text" and value != self.metrics.last_user_text:
                    transcript_changed = True
                    transcript = value
                if key == "last_assistant_text" and value != self.metrics.last_assistant_text:
                    assistant_changed = True
                    assistant_text = value
                setattr(self.metrics, key, value)
            metrics = dict(self.metrics.__dict__)
        self._publish_event({"type": "metric", "metrics": metrics})
        if transcript_changed:
            self._publish_event({"type": "transcript", "text": transcript})
        if assistant_changed:
            self._publish_event({"type": "assistant_text", "text": assistant_text})

    def get_metric(self, key: str) -> Any:
        with self._lock:
            return getattr(self.metrics, key, None)

    def snapshot_metrics(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.metrics.__dict__)

    def log(self, message: str, style: str = "white") -> None:
        now = datetime.now()
        stamp = now.strftime("%H:%M:%S")
        with self._lock:
            self.logs.append((style, f"{stamp}  {message}"))
        self._publish_event(
            {
                "type": "log",
                "message": message,
                "style": style,
                "timestamp": now.isoformat(),
            }
        )

    def start(self) -> None:
        self._running = True
        self._live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=self.config.dashboard_refresh_hz,
            transient=False,
        )
        self._live.start()

    async def refresh_loop(self) -> None:
        while self._running:
            if self._live:
                self._live.update(self._render())
            await asyncio.sleep(1.0 / self.config.dashboard_refresh_hz)

    def stop(self) -> None:
        self.set_state("stopped")
        self._running = False
        if self._live:
            self._live.update(self._render())
            self._live.stop()
            self._live = None

    def _publish_event(self, event: Dict[str, Any]) -> None:
        if self.event_callback is not None:
            with contextlib.suppress(Exception):
                self.event_callback(event)
        if self.event_bus is not None and hasattr(self.event_bus, "publish_threadsafe"):
            with contextlib.suppress(Exception):
                self.event_bus.publish_threadsafe(event)

    @staticmethod
    def _face_mode_for_state(state: str) -> str:
        normalized = state.strip().strip("[]").lower()
        if normalized.startswith("listening"):
            return "listening"
        if normalized.startswith("thinking"):
            return "thinking"
        if normalized.startswith("speaking"):
            return "speaking"
        if normalized.startswith("startup") or normalized.startswith("starting"):
            return "loading"
        if normalized.startswith("error"):
            return "error"
        if normalized == "stopped":
            return "idle"
        return "idle"

    def _system_health_table(self) -> Table:
        table = Table.grid(expand=True)
        table.add_column(justify="left", ratio=1)
        table.add_column(justify="right", ratio=1)

        if psutil:
            mem = psutil.virtual_memory()
            ram = f"{mem.used / 1e9:.1f}/{mem.total / 1e9:.1f} GB ({mem.percent:.0f}%)"
        else:
            ram = "psutil missing"

        vram = "n/a"
        if torch is not None and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                used = total - free
                vram = f"{used / 1e9:.2f}/{total / 1e9:.2f} GB"
            except Exception:
                vram = "cuda query failed"

        with self._lock:
            state = self.metrics.state

        table.add_row("State", state)
        table.add_row("RAM", ram)
        table.add_row("VRAM", vram)
        table.add_row("Speech Services", "OpenAI STT/TTS online | VAD local | LLM local")
        return table

    def _speed_table(self) -> Table:
        with self._lock:
            metrics = TurnMetrics(**self.metrics.__dict__)

        def fmt(value: Optional[float]) -> str:
            return "..." if value is None else f"{value:.3f}s"

        table = Table.grid(expand=True)
        table.add_column(ratio=1)
        table.add_column(justify="right", ratio=1)
        table.add_row("T_STT", fmt(metrics.t_stt))
        table.add_row("T_STT_HTTP", fmt(metrics.t_stt_http))
        table.add_row("T_TurnDetectToSTTStart", fmt(metrics.t_turn_detect_to_stt_start))
        table.add_row("T_FirstToken", fmt(metrics.t_first_token))
        table.add_row("T_AudioGen", fmt(metrics.t_audio_gen))
        table.add_row("T_TTS_HTTP", fmt(metrics.t_tts_http))
        table.add_row("T_TTS_FIRST_BYTE", fmt(metrics.t_tts_first_byte))
        table.add_row("T_TotalToFirstAudio", fmt(metrics.t_total_to_first_audio))
        table.add_row("TTS Chunks", str(metrics.tts_chunks))
        if metrics.last_user_text:
            table.add_row("User", display_arabic(metrics.last_user_text[-70:]))
        if metrics.last_assistant_text:
            table.add_row("Assistant", display_arabic(metrics.last_assistant_text[-70:]))
        return table

    def _logs_panel(self) -> Panel:
        with self._lock:
            rows = list(self.logs)
        text = Text()
        for style, line in rows:
            text.append(line + "\n", style=style)
        return Panel(text, title="Process Logs", border_style="cyan")

    def _render(self) -> Group:
        return Group(
            Panel(self._system_health_table(), title="System Health", border_style="green"),
            Panel(self._speed_table(), title="Speed Meter", border_style="magenta"),
            self._logs_panel(),
        )


class BookRetriever:
    def __init__(self, config: Config, dashboard: TerminalDashboard):
        self.config = config
        self.dashboard = dashboard
        self.index: Any = None
        self.model: Any = None
        self.books: List[Dict[str, Any]] = []
        self.texts: List[str] = []
        self.title_index: List[Tuple[str, str, Dict[str, Any]]] = []
        self.embedding_model = ""
        self.loaded = False
        self.available = False
        self.load_error: Optional[str] = None

    def load(self) -> bool:
        if self.loaded:
            return self.available

        self.loaded = True
        if not self.config.rag_enabled:
            self.dashboard.log("[RAG] disabled by V2V_RAG_ENABLED", "yellow")
            return False

        index_path = self._resolve_path(self.config.rag_index_file)
        metadata_path = self._resolve_path(self.config.rag_metadata_file)
        if not index_path.exists() or not metadata_path.exists():
            self.load_error = f"Missing {index_path.name} or {metadata_path.name}"
            self.dashboard.log(f"[RAG] disabled: {self.load_error}", "yellow")
            return False

        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            self.load_error = str(exc)
            self.dashboard.log(
                "[RAG] disabled: install faiss-cpu and sentence-transformers",
                "yellow",
            )
            return False

        try:
            self.dashboard.set_state("[STARTUP] loading RAG")
            self.dashboard.log(f"[RAG] loading FAISS index from {index_path.name}", "cyan")
            index = faiss.read_index(str(index_path))
            with open(metadata_path, "rb") as f:
                metadata = pickle.load(f)

            books = metadata.get("books") or []
            texts = metadata.get("texts") or []
            if not isinstance(books, list) or not books:
                raise ValueError("books_metadata.pkl does not contain a non-empty books list.")
            if int(index.ntotal) != len(books):
                raise ValueError(
                    f"FAISS vectors ({index.ntotal}) do not match metadata books ({len(books)})."
                )

            embedding_model = metadata.get(
                "embedding_model",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
            self.dashboard.log(f"[RAG] loading embedding model {embedding_model}", "cyan")
            model = SentenceTransformer(embedding_model)

            self.index = index
            self.model = model
            self.books = books
            self.texts = texts if isinstance(texts, list) else []
            self.title_index = self._build_title_index(books)
            self.embedding_model = str(embedding_model)
            self.available = True
            self.dashboard.log(
                f"[RAG] ready: {len(self.books)} books, dim={self.index.d}",
                "bold green",
            )
            return True
        except Exception as exc:
            self.load_error = str(exc)
            self.available = False
            self.dashboard.log(f"[RAG] disabled: {friendly_service_error(exc)}", "yellow")
            return False

    def search(self, query: str, top_k: Optional[int] = None) -> List[BookMatch]:
        query = query.strip()
        if not query:
            return []
        if not self.load():
            return []

        limit = min(top_k or self.config.rag_top_k, len(self.books), int(self.index.ntotal))
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        scores, indices = self.index.search(query_embedding, limit)

        matches: List[BookMatch] = []
        for rank, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(self.books):
                continue
            score = float(scores[0][rank])
            if score < self.config.rag_min_score:
                continue
            matches.append(BookMatch(book=self.books[int(idx)], score=score))
        return matches

    def context_for_query(self, query: str) -> str:
        started_at = time.perf_counter()
        is_book_request = self._looks_like_book_request(query)
        is_availability_check = self._looks_like_availability_check(query)
        is_specific_availability_check = self._looks_like_specific_availability_query(query)
        if not self.load():
            if is_book_request:
                return (
                    "فهرس المكتبة غير متاح تقنياً الآن. لا تقل إن أي كتاب متوفر في المكتبة. "
                    "إذا قدّمت اقتراحاً عاماً، اذكر بوضوح أنه من خارج مكتبتنا."
                )
            return ""

        title_matches = self.find_title_matches(query)
        if is_specific_availability_check:
            elapsed = time.perf_counter() - started_at
            if title_matches:
                self.dashboard.log(
                    f"[RAG] title availability match in {elapsed:.3f}s",
                    "cyan",
                )
                return self._context_from_matches(
                    title_matches,
                    header=(
                        "فحص توفر كتاب محدد في فهرس مكتبة سند. الكتب التالية هي مطابقات عنوان من الفهرس، "
                        "ويُسمح بوصفها بأنها متوفرة فقط حسب حقل التوفر والموقع المذكورين."
                    ),
                )
            self.dashboard.log(
                f"[RAG] title availability miss in {elapsed:.3f}s",
                "yellow",
            )
            return (
                "فحص توفر كتاب محدد في مكتبة سند: لم أجد عنواناً مطابقاً أو قريباً بما يكفي في فهرس FAISS/الميتاداتا. "
                "يجب أن تقول للمستخدم باختصار إن هذا الكتاب غير متاح حالياً في مكتبتنا. "
                "لا ترشح كتاباً بديلاً إلا إذا طلب المستخدم بديلاً أو نوعاً مشابهاً. "
                "إذا ذكرت كتاباً من خارج الفهرس، قل بوضوح إنه اقتراح من خارج مكتبتنا."
            )

        if title_matches and (is_availability_check or self._looks_like_specific_title_query(query)):
            elapsed = time.perf_counter() - started_at
            self.dashboard.log(
                f"[RAG] specific title match in {elapsed:.3f}s",
                "cyan",
            )
            return self._context_from_matches(
                title_matches,
                header=(
                    "المستخدم يسأل عن كتاب محدد. هذه هي مطابقات العنوان الموجودة في فهرس مكتبة سند. "
                    "أجب عنها فقط، ولا تضف كتباً أخرى إلا إذا طلب بدائل."
                ),
            )

        matches = self.search(query)
        elapsed = time.perf_counter() - started_at
        if not matches:
            if self.config.rag_enabled:
                self.dashboard.log(f"[RAG] no FAISS match above threshold in {elapsed:.3f}s", "yellow")
            if is_book_request:
                return (
                    "لم أجد نتيجة مطابقة في فهرس مكتبة سند لهذا الطلب. "
                    "إذا كان المستخدم يسأل عن كتاب محدد، أخبره أنه غير متاح حالياً في مكتبتنا. "
                    "إذا ذكرت كتاباً من خارج الفهرس، قل بوضوح: هذا اقتراح من خارج مكتبتنا. "
                    "اعرض عليه بدائل متاحة من المكتبة إذا أعطاك نوع الكتاب أو اهتمامه."
                )
            return ""

        self.dashboard.log(
            f"[RAG] {len(matches)} FAISS matches in {elapsed:.3f}s",
            "cyan",
        )
        return self._context_from_matches(
            matches,
            header=(
                "نتائج فهرس مكتبة سند التالية من قاعدة FAISS. هذه الكتب فقط يمكن وصفها بأنها متوفرة في مكتبتنا. "
                "رشّح من هذه النتائج قدر الإمكان، من 1 إلى 3 كتب فقط، واذكر العنوان والتصنيف والموقع على الرف ضمن كلام طبيعي. "
                "إذا كان المستخدم يسأل عن كتاب محدد وليس ضمن النتائج، قل إنه غير متاح حالياً في مكتبتنا، ولا تعرض نتيجة مشابهة كأنها نفس الكتاب. "
                "إذا ذكرت كتاباً من خارج النتائج، صرّح بأنه اقتراح من خارج مكتبتنا."
            ),
        )

    def find_title_matches(self, query: str) -> List[BookMatch]:
        if not self.load():
            return []
        normalized_query = self._normalize_for_match(query)
        title_query = self._strip_book_request_terms(normalized_query)
        if not title_query:
            return []

        matches: List[BookMatch] = []
        for _, normalized_title, book in self.title_index:
            if not normalized_title:
                continue
            contains_score = 1.0 if normalized_title in title_query or title_query in normalized_title else 0.0
            ratio = difflib.SequenceMatcher(None, title_query, normalized_title).ratio()
            token_score = self._token_overlap_score(title_query, normalized_title)
            score = max(contains_score, ratio, token_score)
            if score >= self.config.rag_title_match_threshold:
                matches.append(BookMatch(book=book, score=score))

        matches.sort(key=lambda match: match.score, reverse=True)
        return matches[: self.config.rag_top_k]

    def _context_from_matches(self, matches: List[BookMatch], header: str) -> str:
        lines = [header]
        for rank, match in enumerate(matches[: self.config.rag_top_k], start=1):
            book = match.book
            summary = self._truncate(self._field(book, "summary"), self.config.rag_summary_chars)
            lines.append(
                f"{rank}. العنوان: {self._field(book, 'title') or 'غير معروف'} | "
                f"المؤلف: {self._field(book, 'author') or 'غير معروف'} | "
                f"التصنيف: {self._field(book, 'category')} / {self._field(book, 'sub_category')} | "
                f"الفئة العمرية: {self._field(book, 'age_group')} | "
                f"اللغة: {self._field(book, 'language')} | "
                f"التوفر: {self._field(book, 'availability')} | "
                f"الموقع على الرف: {self._field(book, 'location')} | "
                f"الملخص: {summary} | "
                f"score={match.score:.3f}"
            )
        return "\n".join(lines)

    @staticmethod
    def _looks_like_book_request(query: str) -> bool:
        normalized = query.strip().lower()
        if not normalized:
            return False
        terms = (
            "كتاب",
            "كتب",
            "رواية",
            "روايات",
            "قصة",
            "قصص",
            "مؤلف",
            "كاتب",
            "قراءة",
            "اقترح",
            "اقترحلي",
            "رشح",
            "رشّح",
            "نصح",
            "أنصح",
            "رف",
            "متوفر",
            "موجود",
            "عندكم",
            "عندك",
            "book",
            "books",
            "novel",
            "author",
            "read",
            "recommend",
            "available",
            "shelf",
            "library",
            "do you have",
        )
        return any(term in normalized for term in terms)

    @staticmethod
    def _looks_like_availability_check(query: str) -> bool:
        normalized = query.strip().lower()
        terms = (
            "متوفر",
            "متوفرة",
            "موجود",
            "موجودة",
            "عندكم",
            "عندك",
            "بالمكتبة",
            "في المكتبة",
            "على الرف",
            "available",
            "availability",
            "do you have",
            "in library",
            "in the library",
            "on shelf",
        )
        return any(term in normalized for term in terms)

    @classmethod
    def _looks_like_specific_availability_query(cls, query: str) -> bool:
        if not cls._looks_like_availability_check(query):
            return False
        normalized = cls._normalize_for_match(query)
        broad_terms = (
            "كتاب عن",
            "كتب عن",
            "روايه عن",
            "روايات عن",
            "قصص عن",
            "عن مجال",
            "عن موضوع",
            "نوع",
            "تصنيف",
            "مجال",
            "book about",
            "books about",
            "novels about",
        )
        if any(term in normalized for term in broad_terms):
            return False

        stripped = cls._strip_book_request_terms(normalized)
        if not stripped:
            return False
        if re.search(r"[a-z]", stripped):
            return True
        if len(stripped.split()) >= 2:
            return True
        return any(term in normalized.split() for term in ("كتاب", "روايه", "book", "novel"))

    @staticmethod
    def _looks_like_specific_title_query(query: str) -> bool:
        normalized = query.strip().lower()
        terms = (
            "كتاب",
            "رواية",
            "قصة",
            "مؤلف",
            "كاتب",
            "عن كتاب",
            "احكيلي عن",
            "tell me about",
            "book",
            "novel",
        )
        return any(term in normalized for term in terms)

    @classmethod
    def _build_title_index(cls, books: List[Dict[str, Any]]) -> List[Tuple[str, str, Dict[str, Any]]]:
        title_index: List[Tuple[str, str, Dict[str, Any]]] = []
        for book in books:
            title = cls._field(book, "title")
            normalized_title = cls._normalize_for_match(title)
            if normalized_title:
                title_index.append((title, normalized_title, book))
        return title_index

    @staticmethod
    def _normalize_for_match(value: str) -> str:
        value = unicodedata.normalize("NFKC", str(value or "")).lower()
        value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
        replacements = {
            "أ": "ا",
            "إ": "ا",
            "آ": "ا",
            "ٱ": "ا",
            "ى": "ي",
            "ة": "ه",
            "ؤ": "و",
            "ئ": "ي",
        }
        for old, new in replacements.items():
            value = value.replace(old, new)
        value = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in value)
        value = re.sub(r"\s+", " ", value).strip()
        return value

    @classmethod
    def _strip_book_request_terms(cls, value: str) -> str:
        terms = (
            "هل",
            "في",
            "فيه",
            "عندكم",
            "عندك",
            "موجود",
            "موجوده",
            "متوفر",
            "متوفره",
            "كتاب",
            "روايه",
            "قصه",
            "على",
            "الرف",
            "بالمكتبه",
            "المكتبه",
            "do",
            "you",
            "have",
            "is",
            "the",
            "book",
            "novel",
            "available",
            "library",
            "shelf",
        )
        words = [word for word in value.split() if word not in terms]
        return " ".join(words).strip()

    @classmethod
    def _requested_title_for_display(cls, query: str) -> str:
        display = unicodedata.normalize("NFKC", str(query or ""))
        phrases = (
            "في المكتبة",
            "بالمكتبة",
            "على الرف",
            "do you have",
            "in the library",
            "in library",
            "on shelf",
            "هل",
            "كتاب",
            "كتب",
            "رواية",
            "روايات",
            "قصة",
            "قصص",
            "متوفر",
            "متوفرة",
            "موجود",
            "موجودة",
            "عندكم",
            "عندك",
            "do",
            "you",
            "have",
            "is",
            "the",
            "book",
            "novel",
            "available",
            "library",
            "shelf",
        )
        for phrase in phrases:
            display = re.sub(re.escape(phrase), " ", display, flags=re.IGNORECASE)
        display = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in display)
        display = re.sub(r"\s+", " ", display).strip()
        if display:
            return display
        normalized = cls._normalize_for_match(query)
        return cls._strip_book_request_terms(normalized)

    @staticmethod
    def _token_overlap_score(query: str, title: str) -> float:
        query_tokens = {token for token in query.split() if len(token) > 1}
        title_tokens = {token for token in title.split() if len(token) > 1}
        if not query_tokens or not title_tokens:
            return 0.0
        overlap = query_tokens & title_tokens
        return len(overlap) / max(len(query_tokens), len(title_tokens))

    @staticmethod
    def _field(book: Dict[str, Any], key: str) -> str:
        value = book.get(key)
        if value is None:
            return ""
        if isinstance(value, list):
            return ", ".join(str(item).strip() for item in value if str(item).strip())
        return str(value).strip()

    @staticmethod
    def _truncate(value: str, max_chars: int) -> str:
        value = re.sub(r"\s+", " ", value).strip()
        if len(value) <= max_chars:
            return value
        return value[:max_chars].rstrip() + "..."

    @staticmethod
    def _resolve_path(path_value: str) -> Path:
        path = Path(path_value)
        if path.is_absolute():
            return path
        return Path(__file__).resolve().parent / path


class AudioInput:
    def __init__(self, config: Config):
        self.config = config
        self.queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=100)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stream: Optional[sd.InputStream] = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            blocksize=self.config.audio_block_size,
            channels=self.config.channels,
            dtype="float32",
            device=self.config.input_device,
            callback=self._callback,
        )
        self._stream.start()

    def _put_chunk(self, chunk: np.ndarray) -> None:
        try:
            self.queue.put_nowait(chunk)
        except asyncio.QueueFull:
            pass

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if self._loop is None:
            return
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        self._loop.call_soon_threadsafe(self._put_chunk, mono)

    async def read(self) -> np.ndarray:
        return await self.queue.get()

    def clear(self) -> None:
        while True:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class AudioPlayer:
    def __init__(self, config: Config, dashboard: TerminalDashboard):
        self.config = config
        self.dashboard = dashboard
        self._queue: "queue.Queue[Optional[Tuple[np.ndarray, int]]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="audio-playback", daemon=True)
        self._playing = threading.Event()
        self._control_lock = threading.Lock()
        self._interrupt_playback = threading.Event()
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def enqueue(self, audio: np.ndarray, sample_rate: int) -> None:
        self._queue.put((audio, sample_rate))

    def is_playing(self) -> bool:
        return self._playing.is_set() or not self._queue.empty()

    def wait_until_idle(self) -> None:
        self._queue.join()
        while self._playing.is_set():
            time.sleep(0.02)

    def stop_current(self) -> None:
        with self._control_lock:
            self._interrupt_playback.set()
            if self._playing.is_set():
                sd.stop()

    def clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return
            else:
                self._queue.task_done()

    def stop(self) -> None:
        self.stop_current()
        self._queue.put(None)
        if self._started:
            self._thread.join(timeout=2.0)

    def play_pcm_stream(
        self,
        chunks: Iterable[np.ndarray],
        sample_rate: int,
        on_first_audio: Optional[Callable[[], None]] = None,
    ) -> None:
        self._interrupt_playback.clear()
        self._playing.set()
        self.dashboard.set_state("[SPEAKING]")
        self.dashboard.log("[SPEAKING] streaming generated Arabic audio", "green")
        first_audio_sent = False
        try:
            with self._control_lock:
                stream = sd.OutputStream(
                    samplerate=sample_rate,
                    channels=1,
                    dtype="float32",
                    device=self.config.output_device,
                )
                stream.start()
            try:
                for audio in chunks:
                    if self._interrupt_playback.is_set():
                        break
                    audio = prepare_playback_audio(
                        audio,
                        gain=self.config.playback_gain,
                        peak_limit=self.config.playback_peak_limit,
                    )
                    if audio.size == 0:
                        continue
                    if not first_audio_sent:
                        first_audio_sent = True
                        if on_first_audio is not None:
                            on_first_audio()
                    stream.write(audio.reshape(-1, 1))
            finally:
                with self._control_lock:
                    stream.stop()
                    stream.close()
        except Exception as exc:
            if not self._interrupt_playback.is_set():
                raise
        finally:
            self._playing.clear()
            self._interrupt_playback.clear()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                audio, sample_rate = item
                audio = prepare_playback_audio(
                    audio,
                    gain=self.config.playback_gain,
                    peak_limit=self.config.playback_peak_limit,
                )
                audio = apply_edge_fade(audio, sample_rate, self.config.playback_fade_ms)
                self._interrupt_playback.clear()
                self._playing.set()
                self.dashboard.set_state("[SPEAKING]")
                self.dashboard.log("[SPEAKING] playing generated Arabic audio", "green")
                with self._control_lock:
                    sd.play(audio, sample_rate, device=self.config.output_device)
                sd.wait()
            finally:
                self._playing.clear()
                self._queue.task_done()


class SileroTurnDetector:
    def __init__(self, config: Config, vad_model: Any, vad_iterator_cls: Any):
        if torch is None:
            raise RuntimeError("PyTorch is required for Silero VAD.")

        self.config = config
        self.iterator = vad_iterator_cls(
            vad_model,
            threshold=config.vad_threshold,
            sampling_rate=config.sample_rate,
            min_silence_duration_ms=config.vad_min_silence_ms,
            speech_pad_ms=config.vad_speech_pad_ms,
        )
        self.pre_roll_chunks = max(1, int(config.pre_roll_seconds * config.sample_rate / config.audio_block_size))
        self.pre_roll: Deque[np.ndarray] = deque(maxlen=self.pre_roll_chunks)
        self.current: List[np.ndarray] = []
        self.vad_frame_size = 512 if config.sample_rate == 16_000 else 256
        self.vad_buffer = np.zeros(0, dtype=np.float32)
        self.triggered = False
        self.turn_started_at: Optional[float] = None

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        was_triggered = self.triggered
        self.pre_roll.append(chunk)

        result: Optional[Dict[str, Any]] = None
        self.vad_buffer = np.concatenate((self.vad_buffer, chunk.astype(np.float32, copy=False)))
        while self.vad_buffer.size >= self.vad_frame_size:
            frame = np.ascontiguousarray(self.vad_buffer[: self.vad_frame_size], dtype=np.float32)
            self.vad_buffer = self.vad_buffer[self.vad_frame_size :]
            result = self.iterator(torch.from_numpy(frame), return_seconds=False)
            if result and "start" in result and not self.triggered:
                self.triggered = True
                self.turn_started_at = time.perf_counter()
                self.current = list(self.pre_roll)
            if result and "end" in result:
                break

        if was_triggered:
            self.current.append(chunk)

        too_long = (
            self.turn_started_at is not None
            and time.perf_counter() - self.turn_started_at >= self.config.max_turn_seconds
        )
        ended = bool(result and "end" in result)

        if self.triggered and (ended or too_long):
            audio = np.concatenate(self.current).astype(np.float32) if self.current else np.zeros(0, dtype=np.float32)
            self.reset()
            return audio

        return None

    def reset(self) -> None:
        self.current = []
        self.vad_buffer = np.zeros(0, dtype=np.float32)
        self.triggered = False
        self.turn_started_at = None
        try:
            self.iterator.reset_states()
        except Exception:
            pass


class SentenceChunker:
    SENTENCE_END_RE = re.compile(r"[\.!\?؟،]+(?=\s|$)", re.DOTALL)

    def __init__(self, min_chunk_chars: int):
        self.min_chunk_chars = min_chunk_chars
        self.buffer = ""

    def push(self, token: str) -> List[str]:
        self.buffer += token
        chunks: List[str] = []
        while True:
            split_at: Optional[int] = None
            for match in self.SENTENCE_END_RE.finditer(self.buffer):
                candidate = self.buffer[: match.end()].strip()
                if len(candidate) >= self.min_chunk_chars:
                    split_at = match.end()
                    break
            if split_at is None:
                break
            candidate = self.buffer[:split_at].strip()
            chunks.append(candidate)
            self.buffer = self.buffer[split_at:].lstrip()
        return chunks

    def flush(self) -> Optional[str]:
        text = self.buffer.strip()
        self.buffer = ""
        return text or None


class RealtimeTranscriber:
    def __init__(
        self,
        config: Config,
        dashboard: TerminalDashboard,
        should_send_audio: Optional[Callable[[], bool]] = None,
    ):
        self.config = config
        self.dashboard = dashboard
        self.should_send_audio = should_send_audio
        self._delta_parts: List[str] = []

    def _websocket_url(self) -> str:
        base = self.config.openai_api_base.rstrip("/")
        parsed = urlsplit(base)
        scheme = "wss" if parsed.scheme in {"", "http", "https"} else parsed.scheme
        if parsed.scheme == "http":
            scheme = "ws"

        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = f"{path}/realtime"
        else:
            path = f"{path}/v1/realtime" if path else "/v1/realtime"

        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query["intent"] = "transcription"
        return urlunsplit((scheme, parsed.netloc, path, urlencode(query), ""))

    def _headers(self) -> Dict[str, str]:
        if not self.config.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it before using realtime STT."
            )
        return {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "User-Agent": "arabic-v2v-openai/realtime-stt",
        }

    def session_update_payload(self) -> Dict[str, Any]:
        return {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {
                            "type": "audio/pcm",
                            "rate": self.config.realtime_input_sample_rate,
                        },
                        "transcription": {
                            "model": self.config.openai_stt_model,
                            "language": self.config.openai_stt_language_code,
                            "prompt": self.config.openai_stt_prompt,
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": self.config.realtime_vad_threshold,
                            "silence_duration_ms": self.config.realtime_silence_duration_ms,
                            "prefix_padding_ms": self.config.realtime_prefix_padding_ms,
                        },
                    }
                },
            },
        }

    def _connect(self, url: str, headers: Dict[str, str]) -> Any:
        if websockets is None:
            raise RuntimeError(
                "The websockets package is required for realtime STT. "
                "Install it with: python -m pip install websockets"
            )
        kwargs = {
            "open_timeout": self.config.openai_connect_timeout_seconds,
            "ping_interval": 20,
            "ping_timeout": 20,
        }
        try:
            return websockets.connect(url, additional_headers=headers, **kwargs)
        except TypeError:
            return websockets.connect(url, extra_headers=headers, **kwargs)

    async def _send_session_update(self, websocket: Any) -> None:
        await websocket.send(json.dumps(self.session_update_payload(), ensure_ascii=False))

    async def _send_audio_loop(self, websocket: Any, audio_in: AudioInput) -> None:
        while True:
            chunk = await audio_in.read()
            if self.should_send_audio is not None and not self.should_send_audio():
                continue
            audio_b64 = audio_chunk_to_realtime_base64(
                chunk,
                src_rate=self.config.sample_rate,
                target_rate=self.config.realtime_input_sample_rate,
            )
            if not audio_b64:
                continue
            await websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": audio_b64,
                    }
                )
            )

    def _completed_text_from_event(self, event: Dict[str, Any]) -> str:
        text = str(
            event.get("transcript")
            or event.get("text")
            or event.get("delta")
            or ""
        ).strip()
        if text:
            return text
        return "".join(self._delta_parts).strip()

    def _log_error_event(self, event: Dict[str, Any]) -> None:
        error = event.get("error") or event
        if isinstance(error, dict):
            message = str(error.get("message") or error.get("code") or error)
        else:
            message = str(error)
        if "401" in message or "auth" in message.lower() or "api key" in message.lower():
            message = (
                f"{message} Check OPENAI_API_KEY and make sure the key has access "
                "to the Realtime API."
            )
        self.dashboard.log(f"[REALTIME_STT ERROR] {message}", "bold red")

    async def _handle_event(self, event: Dict[str, Any]) -> Optional[str]:
        event_type = str(event.get("type", ""))
        if event_type == "conversation.item.input_audio_transcription.delta":
            delta = str(event.get("delta") or event.get("text") or "")
            if delta:
                self._delta_parts.append(delta)
            return None
        if event_type == "conversation.item.input_audio_transcription.completed":
            transcript = self._completed_text_from_event(event)
            self._delta_parts = []
            if transcript:
                self.dashboard.log(
                    f"[REALTIME_STT FINAL] {display_arabic(transcript)}",
                    "bold white",
                )
                return transcript
            return None
        if event_type == "input_audio_buffer.speech_started":
            self.dashboard.log("[REALTIME_STT] speech started", "green")
            return None
        if event_type == "input_audio_buffer.speech_stopped":
            self.dashboard.log("[REALTIME_STT] speech stopped", "yellow")
            return None
        if event_type == "input_audio_buffer.committed":
            self.dashboard.log("[REALTIME_STT] audio committed", "cyan")
            return None
        if event_type == "error":
            self._log_error_event(event)
            return None
        return None

    async def transcripts(self, audio_in: AudioInput) -> AsyncIterator[str]:
        url = self._websocket_url()
        headers = self._headers()
        reconnect_delay = 1.0

        while True:
            sender_task: Optional[asyncio.Task[None]] = None
            recv_task: Optional[asyncio.Task[Any]] = None
            try:
                self.dashboard.log("[REALTIME_STT] connecting", "cyan")
                async with self._connect(url, headers) as websocket:
                    self.dashboard.log("[REALTIME_STT] connected", "bold green")
                    await self._send_session_update(websocket)
                    reconnect_delay = 1.0
                    sender_task = asyncio.create_task(
                        self._send_audio_loop(websocket, audio_in)
                    )

                    while True:
                        recv_task = asyncio.create_task(websocket.recv())
                        done, pending = await asyncio.wait(
                            {recv_task, sender_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if sender_task in done:
                            with contextlib.suppress(asyncio.CancelledError):
                                sender_task.result()
                            break
                        raw = recv_task.result()
                        recv_task = None
                        try:
                            event = json.loads(raw)
                        except (TypeError, json.JSONDecodeError):
                            self.dashboard.log("[REALTIME_STT ERROR] bad event payload", "red")
                            continue
                        transcript = await self._handle_event(event)
                        if transcript:
                            yield transcript
                        for task in pending:
                            if task is not sender_task:
                                task.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = str(exc)
                if "401" in message or "Unauthorized" in message:
                    self.dashboard.log(
                        "[REALTIME_STT ERROR] OpenAI rejected the realtime connection. "
                        "Check OPENAI_API_KEY.",
                        "bold red",
                    )
                else:
                    self.dashboard.log(f"[REALTIME_STT ERROR] {message}", "bold red")
                self.dashboard.log("[REALTIME_STT] reconnect attempt", "yellow")
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2.0, 10.0)
            finally:
                if recv_task is not None and not recv_task.done():
                    recv_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await recv_task
                if sender_task is not None:
                    if not sender_task.done():
                        sender_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await sender_task


class ModelManager:
    def __init__(self, config: Config, dashboard: TerminalDashboard):
        self.config = config
        self.dashboard = dashboard
        self.vad_model: Any = None
        self.vad_iterator_cls: Any = None
        self.tts_sample_rate: Optional[int] = None
        self.tts_available = config.tts_enabled
        self.http = requests.Session()
        self.http.headers.update({"User-Agent": "arabic-v2v-openai/low-latency"})
        if config.openai_disable_proxies:
            self.http.trust_env = False
        self.ollama = Client(host=config.ollama_host)

    def _require_openai_key(self) -> str:
        if not self.config.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it in your terminal before running this copy."
            )
        return self.config.openai_api_key

    def _openai_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_openai_key()}",
            "User-Agent": "arabic-v2v-openai/low-latency",
        }

    def _openai_timeout(self) -> Tuple[float, float]:
        return (
            self.config.openai_connect_timeout_seconds,
            self.config.openai_read_timeout_seconds,
        )

    def _log_network_timing(
        self,
        endpoint: str,
        started_at: float,
        headers_at: Optional[float],
        finished_at: float,
        response_size_bytes: int,
    ) -> None:
        if not self.config.network_debug:
            return
        headers_text = "n/a" if headers_at is None else f"{headers_at - started_at:.3f}s"
        self.dashboard.log(
            f"[NET {endpoint}] headers={headers_text} total={finished_at - started_at:.3f}s "
            f"bytes={response_size_bytes}",
            "cyan",
        )

    @staticmethod
    def _response_error(response: requests.Response) -> str:
        text = response.text.strip()
        if len(text) > 500:
            text = text[:500] + "..."
        return f"OpenAI HTTP {response.status_code}: {text}"

    def preload_and_warmup(self) -> None:
        self.dashboard.log("Sequential pre-load started", "cyan")
        if self.config.network_debug:
            self.dashboard.log(
                f"[NET] mode={self.config.network_mode} "
                f"timeout=({self.config.openai_connect_timeout_seconds:.1f}s, "
                f"{self.config.openai_read_timeout_seconds:.1f}s) "
                f"disable_proxies={self.config.openai_disable_proxies}",
                "cyan",
            )
            if self.config.vpn_hint_enabled:
                self.dashboard.log(
                    "VPN detected or possible: for lowest latency, use split tunneling for api.openai.com "
                    "if allowed, or choose a VPN server geographically close to OpenAI/API region. "
                    "Prefer WireGuard/UDP when available. Test T_STT_HTTP and T_TTS_HTTP with and without VPN.",
                    "yellow",
                )
        self._load_stt()
        self._warmup_stt()
        if self.config.network_mode not in REALTIME_STT_MODES:
            self._load_vad()
            self._warmup_vad()
        self._warmup_ollama()
        if self.config.tts_enabled:
            self._load_tts_with_oom_guard()
            if self.tts_available:
                self._warmup_tts_with_oom_guard()
        self.dashboard.log("All available models are resident and warmed up", "bold green")

    def _load_stt(self) -> None:
        self.dashboard.set_state("[STARTUP] loading STT")
        self._require_openai_key()
        self.dashboard.log(
            f"Using OpenAI STT model {self.config.openai_stt_model}",
            "cyan",
        )

    def _warmup_stt(self) -> None:
        self.dashboard.log("Skipping OpenAI STT warmup to avoid spending credits", "cyan")

    def _load_vad(self) -> None:
        self.dashboard.set_state("[STARTUP] loading VAD")
        self.dashboard.log("Loading Silero VAD on CPU", "cyan")
        try:
            from silero_vad import VADIterator, load_silero_vad

            self.vad_model = load_silero_vad()
            self.vad_iterator_cls = VADIterator
        except ModuleNotFoundError:
            if torch is None:
                raise RuntimeError(
                    "Silero VAD is not installed and PyTorch is unavailable. "
                    "Install it with: python -m pip install silero-vad"
                )
            self.dashboard.log("silero-vad package missing; trying Torch Hub fallback", "yellow")
            try:
                self.vad_model, utils = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    force_reload=False,
                    onnx=False,
                    trust_repo=True,
                )
                self.vad_iterator_cls = utils[3]
            except Exception as exc:
                raise RuntimeError(
                    "Silero VAD is required for instant speech detection. "
                    "Install it with: python -m pip install silero-vad"
                ) from exc
        try:
            self.vad_model.to("cpu")
        except Exception:
            pass

    def _warmup_vad(self) -> None:
        self.dashboard.log("Warming Silero VAD", "cyan")
        detector = SileroTurnDetector(self.config, self.vad_model, self.vad_iterator_cls)
        for _ in range(4):
            detector.feed(np.zeros(self.config.audio_block_size, dtype=np.float32))

    def _warmup_ollama(self) -> None:
        self.dashboard.set_state("[STARTUP] loading LLM")
        self.dashboard.log(
            f"Loading Ollama model {self.config.ollama_model} "
            f"with keep_alive={self.config.ollama_keep_alive} and num_ctx={self.config.ollama_num_ctx}",
            "cyan",
        )
        response = self.ollama.chat(
            model=self.config.ollama_model,
            messages=[{"role": "user", "content": self.config.warmup_user_text}],
            stream=False,
            keep_alive=self.config.ollama_keep_alive,
            options={
                "num_ctx": self.config.ollama_num_ctx,
                "num_predict": 2,
                "temperature": 0.0,
            },
        )
        _ = response.get("message", {}).get("content", "")

    def _load_tts_with_oom_guard(self) -> None:
        self.dashboard.set_state("[STARTUP] loading TTS")
        self._require_openai_key()
        self.tts_available = True
        self.dashboard.log(
            f"Using OpenAI TTS voice {self.config.openai_tts_voice} "
            f"with model {self.config.openai_tts_model}",
            "cyan",
        )

    def _warmup_tts_with_oom_guard(self) -> None:
        self.dashboard.log("Skipping OpenAI TTS warmup to avoid spending credits", "cyan")

    def transcribe(self, audio: np.ndarray) -> str:
        if self.config.network_mode == "streaming_stt":
            try:
                return self.transcribe_streaming_completed_blocking(audio)
            except Exception as exc:
                self.dashboard.log(
                    f"[STT STREAM FALLBACK] {friendly_service_error(exc)}",
                    "yellow",
                )
        return self.transcribe_blocking(audio)

    def transcribe_blocking(self, audio: np.ndarray) -> str:
        audio = np.asarray(audio, dtype=np.float32)
        wav_bytes = float_audio_to_wav_bytes(audio, self.config.sample_rate)
        url = f"{self.config.openai_api_base.rstrip('/')}/v1/audio/transcriptions"
        files = {"file": ("turn.wav", wav_bytes, "audio/wav")}
        data = {
            "model": self.config.openai_stt_model,
            "language": self.config.openai_stt_language_code,
            "response_format": "json",
            "temperature": str(self.config.openai_stt_temperature),
        }
        if self.config.openai_stt_prompt:
            data["prompt"] = self.config.openai_stt_prompt
        started_at = time.perf_counter()
        headers_at: Optional[float] = None
        content = b""
        with self.http.post(
            url,
            headers=self._openai_headers(),
            files=files,
            data=data,
            timeout=self._openai_timeout(),
            stream=True,
        ) as response:
            headers_at = time.perf_counter()
            content = response.content
            finished_at = time.perf_counter()
            self.dashboard.set_metric(t_stt_http=finished_at - started_at)
            self._log_network_timing("STT", started_at, headers_at, finished_at, len(content))
            if not response.ok:
                raise RuntimeError(self._response_error(response))
        payload = json.loads(content.decode("utf-8"))
        return str(payload.get("text", "")).strip()

    def transcribe_streaming_completed_blocking(self, audio: np.ndarray) -> str:
        audio = np.asarray(audio, dtype=np.float32)
        wav_bytes = float_audio_to_wav_bytes(audio, self.config.sample_rate)
        url = f"{self.config.openai_api_base.rstrip('/')}/v1/audio/transcriptions"
        files = {"file": ("turn.wav", wav_bytes, "audio/wav")}
        data = {
            "model": self.config.openai_stt_model,
            "language": self.config.openai_stt_language_code,
            "response_format": "text",
            "stream": "true",
            "temperature": str(self.config.openai_stt_temperature),
        }
        if self.config.openai_stt_prompt:
            data["prompt"] = self.config.openai_stt_prompt
        started_at = time.perf_counter()
        headers_at: Optional[float] = None
        response_size = 0
        transcript_parts: List[str] = []
        with self.http.post(
            url,
            headers=self._openai_headers(),
            files=files,
            data=data,
            timeout=self._openai_timeout(),
            stream=True,
        ) as response:
            headers_at = time.perf_counter()
            if not response.ok:
                content = response.content
                finished_at = time.perf_counter()
                self.dashboard.set_metric(t_stt_http=finished_at - started_at)
                self._log_network_timing("STT", started_at, headers_at, finished_at, len(content))
                raise RuntimeError(self._response_error(response))
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                encoded_len = len(line.encode("utf-8", errors="ignore"))
                response_size += encoded_len
                if line.startswith("event:"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                if line.startswith("{"):
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    event_type = str(event.get("type", ""))
                    if event_type == "transcript.text.delta":
                        transcript_parts.append(str(event.get("delta", "")))
                    elif event_type == "transcript.text.done":
                        transcript_parts = [str(event.get("text", "") or event.get("transcript", ""))]
                else:
                    transcript_parts.append(line)
            finished_at = time.perf_counter()
        self.dashboard.set_metric(t_stt_http=finished_at - started_at)
        self._log_network_timing("STT", started_at, headers_at, finished_at, response_size)
        transcript = "".join(transcript_parts).strip()
        if not transcript:
            raise RuntimeError("Streaming STT returned an empty transcript.")
        return transcript

    def generate_tts_blocking(self, text: str) -> Tuple[np.ndarray, int]:
        if not self.tts_available:
            return np.zeros(0, dtype=np.float32), self.config.sample_rate

        clean = clean_for_tts(text, self.config.tts_max_chars)
        if not clean:
            return np.zeros(0, dtype=np.float32), self.config.sample_rate

        url = (
            f"{self.config.openai_api_base.rstrip('/')}"
            "/v1/audio/speech"
        )
        headers = self._openai_headers()
        headers["Content-Type"] = "application/json"
        started_at = time.perf_counter()
        headers_at: Optional[float] = None
        first_byte_at: Optional[float] = None
        chunks: List[bytes] = []
        response_size = 0
        with self.http.post(
            url,
            headers=headers,
            json={
                "model": self.config.openai_tts_model,
                "voice": self.config.openai_tts_voice,
                "input": clean,
                "instructions": self.config.openai_tts_instructions,
                "response_format": self.config.openai_tts_response_format,
            },
            timeout=self._openai_timeout(),
            stream=True,
        ) as response:
            headers_at = time.perf_counter()
            if not response.ok:
                content = response.content
                finished_at = time.perf_counter()
                self.dashboard.set_metric(t_tts_http=finished_at - started_at)
                self._log_network_timing("TTS", started_at, headers_at, finished_at, len(content))
                raise RuntimeError(self._response_error(response))
            for chunk in response.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                if first_byte_at is None:
                    first_byte_at = time.perf_counter()
                    self.dashboard.set_metric(t_tts_first_byte=first_byte_at - started_at)
                response_size += len(chunk)
                chunks.append(chunk)
            finished_at = time.perf_counter()
        self.dashboard.set_metric(t_tts_http=finished_at - started_at)
        self._log_network_timing("TTS", started_at, headers_at, finished_at, response_size)
        return decode_audio_bytes_to_float32(b"".join(chunks))

    def stream_tts_to_player_blocking(
        self,
        text: str,
        player: AudioPlayer,
        on_first_audio: Optional[Callable[[], None]] = None,
    ) -> bool:
        if not self.tts_available:
            return False

        clean = clean_for_tts(text, self.config.tts_max_chars)
        if not clean:
            return False

        url = (
            f"{self.config.openai_api_base.rstrip('/')}"
            "/v1/audio/speech"
        )
        headers = self._openai_headers()
        headers["Content-Type"] = "application/json"
        started_at = time.perf_counter()
        headers_at: Optional[float] = None
        first_byte_at: Optional[float] = None
        finished_at = started_at
        response_size = 0
        pending = b""

        with self.http.post(
            url,
            headers=headers,
            json={
                "model": self.config.openai_tts_model,
                "voice": self.config.openai_tts_voice,
                "input": clean,
                "instructions": self.config.openai_tts_instructions,
                "response_format": "pcm",
                "stream_format": "audio",
            },
            timeout=self._openai_timeout(),
            stream=True,
        ) as response:
            headers_at = time.perf_counter()
            if not response.ok:
                content = response.content
                finished_at = time.perf_counter()
                self.dashboard.set_metric(t_tts_http=finished_at - started_at)
                self._log_network_timing("TTS", started_at, headers_at, finished_at, len(content))
                raise RuntimeError(self._response_error(response))

            def audio_chunks() -> Iterable[np.ndarray]:
                nonlocal first_byte_at, finished_at, pending, response_size
                for chunk in response.iter_content(chunk_size=4096):
                    if not chunk:
                        continue
                    if first_byte_at is None:
                        first_byte_at = time.perf_counter()
                        self.dashboard.set_metric(t_tts_first_byte=first_byte_at - started_at)
                    response_size += len(chunk)
                    pending += chunk
                    usable_bytes = len(pending) - (len(pending) % 2)
                    if usable_bytes <= 0:
                        continue
                    pcm = pending[:usable_bytes]
                    pending = pending[usable_bytes:]
                    yield pcm16_bytes_to_float32(pcm)
                finished_at = time.perf_counter()

            player.play_pcm_stream(audio_chunks(), 24_000, on_first_audio=on_first_audio)

        if finished_at == started_at:
            finished_at = time.perf_counter()
        self.dashboard.set_metric(t_tts_http=finished_at - started_at)
        self._log_network_timing("TTS", started_at, headers_at, finished_at, response_size)
        return first_byte_at is not None

    async def stream_llm(self, messages: List[Dict[str, str]]) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        out: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue()

        def worker() -> None:
            try:
                stream = self.ollama.chat(
                    model=self.config.ollama_model,
                    messages=messages,
                    stream=True,
                    keep_alive=self.config.ollama_keep_alive,
                    options={
                        "num_ctx": self.config.ollama_num_ctx,
                        "num_predict": self.config.ollama_num_predict,
                        "temperature": self.config.ollama_temperature,
                        "top_p": self.config.ollama_top_p,
                        "repeat_penalty": self.config.ollama_repeat_penalty,
                    },
                )
                for chunk in stream:
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        loop.call_soon_threadsafe(out.put_nowait, ("token", token))
                loop.call_soon_threadsafe(out.put_nowait, ("done", None))
            except Exception as exc:
                loop.call_soon_threadsafe(out.put_nowait, ("error", exc))

        threading.Thread(target=worker, name="ollama-stream", daemon=True).start()

        while True:
            kind, payload = await out.get()
            if kind == "token":
                yield str(payload)
            elif kind == "error":
                raise payload
            else:
                return


class TTSChunkPipeline:
    def __init__(
        self,
        manager: ModelManager,
        player: AudioPlayer,
        dashboard: TerminalDashboard,
        turn_detected_at: Optional[float] = None,
    ):
        self.manager = manager
        self.player = player
        self.dashboard = dashboard
        self.turn_detected_at = turn_detected_at
        self.queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        self.first_request_at: Optional[float] = None
        self.first_audio_done = False
        self.chunks_generated = 0
        self.task: Optional[asyncio.Task[None]] = None

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    async def enqueue(self, text: str) -> None:
        if not self.manager.tts_available:
            return
        if self.first_request_at is None:
            self.first_request_at = time.perf_counter()
        await self.queue.put(text)

    async def finish(self) -> None:
        await self.queue.put(None)
        if self.task is not None:
            await self.task

    def _mark_first_audio(self) -> None:
        if self.first_audio_done:
            return
        now = time.perf_counter()
        base = self.first_request_at or now
        metrics = {"t_audio_gen": now - base}
        if self.turn_detected_at is not None:
            metrics["t_total_to_first_audio"] = now - self.turn_detected_at
        self.dashboard.set_metric(**metrics)
        self.first_audio_done = True

    async def _run(self) -> None:
        while True:
            text = await self.queue.get()
            if text is None:
                return
            self.dashboard.log(f"[TTS] queued sentence: {display_arabic(text[:80])}", "yellow")
            self.chunks_generated += 1
            self.dashboard.set_metric(tts_chunks=self.chunks_generated)
            try:
                if self.manager.config.network_mode == "streaming_tts":
                    streamed = await asyncio.to_thread(
                        self.manager.stream_tts_to_player_blocking,
                        text,
                        self.player,
                        self._mark_first_audio,
                    )
                    if streamed:
                        continue
                    self.dashboard.log("[TTS STREAM FALLBACK] empty stream; using blocking TTS", "yellow")
                audio, sample_rate = await asyncio.to_thread(self.manager.generate_tts_blocking, text)
            except Exception as exc:
                if self.manager.config.network_mode == "streaming_tts":
                    self.dashboard.log(
                        f"[TTS STREAM FALLBACK] {friendly_service_error(exc)}",
                        "yellow",
                    )
                    try:
                        audio, sample_rate = await asyncio.to_thread(self.manager.generate_tts_blocking, text)
                    except Exception as fallback_exc:
                        self.manager.tts_available = False
                        self.dashboard.log(f"[TTS ERROR] {friendly_service_error(fallback_exc)}", "bold red")
                        return
                else:
                    self.manager.tts_available = False
                    self.dashboard.log(f"[TTS ERROR] {friendly_service_error(exc)}", "bold red")
                    return
            if audio.size > 0:
                self._mark_first_audio()
                self.player.enqueue(audio, sample_rate)


class Orchestrator:
    def __init__(
        self,
        config: Config,
        event_bus: Optional[Any] = None,
        dashboard: Optional[TerminalDashboard] = None,
        turn_lock: Optional[asyncio.Lock] = None,
    ):
        self.config = config
        self.dashboard = dashboard or TerminalDashboard(config, event_bus=event_bus)
        self.manager = ModelManager(config, self.dashboard)
        self.retriever = BookRetriever(config, self.dashboard)
        self.audio_in = AudioInput(config)
        self.audio_player = AudioPlayer(config, self.dashboard)
        self.history: List[Dict[str, str]] = [{"role": "system", "content": config.system_prompt}]
        self.stop_event = asyncio.Event()
        self.turn_lock = turn_lock or asyncio.Lock()
        self._pending_text_turn_metrics: Dict[str, Any] = {}

    async def run(self) -> None:
        self.dashboard.start()
        refresh_task = asyncio.create_task(self.dashboard.refresh_loop())
        rag_load_task = asyncio.create_task(asyncio.to_thread(self.retriever.load))
        self.audio_player.start()

        try:
            await asyncio.to_thread(self.manager.preload_and_warmup)
            await rag_load_task
            if self.config.network_mode in REALTIME_STT_MODES:
                await self._realtime_stt_loop()
            else:
                detector = SileroTurnDetector(
                    self.config,
                    self.manager.vad_model,
                    self.manager.vad_iterator_cls,
                )
                self.audio_in.start(asyncio.get_running_loop())
                self.dashboard.set_state("[LISTENING]")
                self.dashboard.log("[LISTENING] microphone is live", "green")
                await self._listen_loop(detector)
        finally:
            self.audio_in.stop()
            self.audio_player.stop()
            self.dashboard.stop()
            if not rag_load_task.done():
                rag_load_task.cancel()
            refresh_task.cancel()

    async def _listen_loop(self, detector: SileroTurnDetector) -> None:
        while not self.stop_event.is_set():
            chunk = await self.audio_in.read()
            if self.audio_player.is_playing():
                if not self.config.barge_in_enabled:
                    self.audio_in.clear()
                    continue
                was_triggered = detector.triggered
                utterance = detector.feed(chunk)
                if detector.triggered and not was_triggered:
                    self.audio_player.stop_current()
                    self.audio_player.clear_queue()
                    self.dashboard.log("[BARGE-IN] user speech interrupted playback", "yellow")
                    continue
            else:
                utterance = detector.feed(chunk)
            if utterance is not None and utterance.size > 0:
                turn_detected_at = time.perf_counter()
                async with self.turn_lock:
                    await self._handle_turn(utterance, turn_detected_at)
                detector.reset()
                self.audio_in.clear()
                self.dashboard.set_state("[LISTENING]")
                self.dashboard.log("[LISTENING] ready for the next turn", "green")

    async def _realtime_stt_loop(self) -> None:
        self.audio_in.start(asyncio.get_running_loop())
        transcriber = RealtimeTranscriber(
            self.config,
            self.dashboard,
            should_send_audio=lambda: self.config.barge_in_enabled or not self.audio_player.is_playing(),
        )
        self.dashboard.set_state("[LISTENING:REALTIME_STT]")
        self.dashboard.log("[LISTENING:REALTIME_STT] microphone is live", "green")

        async for transcript in transcriber.transcripts(self.audio_in):
            if self.stop_event.is_set():
                return
            self.dashboard.log(
                f"[REALTIME_STT TRANSCRIPT] {display_arabic(transcript)}",
                "bold white",
            )
            if self.audio_player.is_playing():
                if not self.config.barge_in_enabled:
                    self.dashboard.log(
                        "[REALTIME_STT] ignored transcript during playback",
                        "yellow",
                    )
                    continue
                self.audio_player.stop_current()
                self.audio_player.clear_queue()
                self.dashboard.log("[BARGE-IN] realtime transcript interrupted playback", "yellow")

            async with self.turn_lock:
                await self._handle_text_turn(transcript, time.perf_counter())
            self.audio_in.clear()
            self.dashboard.set_state("[LISTENING:REALTIME_STT]")
            self.dashboard.log("[LISTENING:REALTIME_STT] ready for the next turn", "green")

    async def _handle_turn(self, audio: np.ndarray, turn_detected_at: Optional[float] = None) -> None:
        self.dashboard.set_metric(
            t_stt=None,
            t_stt_http=None,
            t_turn_detect_to_stt_start=None,
            t_first_token=None,
            t_audio_gen=None,
            t_tts_http=None,
            t_tts_first_byte=None,
            t_total_to_first_audio=None,
            tts_chunks=0,
            last_user_text="",
            last_assistant_text="",
        )
        self.dashboard.set_state("[THINKING]")
        self.dashboard.log("[THINKING] speech ended, starting STT", "yellow")

        stt_started = time.perf_counter()
        turn_detect_to_stt_start: Optional[float] = None
        if turn_detected_at is not None:
            turn_detect_to_stt_start = stt_started - turn_detected_at
        try:
            user_text = await asyncio.to_thread(self.manager.transcribe, audio)
        except Exception as exc:
            t_stt = time.perf_counter() - stt_started
            self.dashboard.set_metric(t_stt=t_stt, last_user_text="")
            self.dashboard.log(f"[STT ERROR] {friendly_service_error(exc)}", "bold red")
            return
        t_stt = time.perf_counter() - stt_started
        self._pending_text_turn_metrics = {
            "t_stt": t_stt,
            "t_stt_http": self.dashboard.get_metric("t_stt_http"),
            "t_turn_detect_to_stt_start": turn_detect_to_stt_start,
        }
        await self._handle_text_turn(user_text, turn_detected_at)

    async def _handle_text_turn(self, user_text: str, turn_detected_at: Optional[float] = None) -> None:
        pending_metrics = dict(self._pending_text_turn_metrics)
        self._pending_text_turn_metrics = {}
        self.dashboard.set_metric(
            t_stt=None,
            t_stt_http=None,
            t_turn_detect_to_stt_start=None,
            t_first_token=None,
            t_audio_gen=None,
            t_tts_http=None,
            t_tts_first_byte=None,
            t_total_to_first_audio=None,
            tts_chunks=0,
            last_user_text=user_text,
            last_assistant_text="",
        )
        if pending_metrics:
            self.dashboard.set_metric(**pending_metrics)

        if not user_text:
            self.dashboard.log("[LISTENING] no clear Arabic speech detected", "red")
            return

        self.dashboard.set_state("[THINKING]")
        self.dashboard.log(f"[STT] {display_arabic(user_text)}", "bold white")
        self._append_history("user", user_text)

        rag_context = await asyncio.to_thread(self.retriever.context_for_query, user_text)
        messages = list(self.history)
        if rag_context:
            messages.insert(-1, {"role": "system", "content": rag_context})
        messages.insert(-1, {"role": "system", "content": self._turn_answer_policy()})
        full_reply = ""
        first_token_seen = False
        llm_started = time.perf_counter()
        chunker = SentenceChunker(self.config.tts_min_chunk_chars)
        tts_pipeline = TTSChunkPipeline(
            self.manager,
            self.audio_player,
            self.dashboard,
            turn_detected_at=turn_detected_at,
        )
        tts_pipeline.start()

        self.dashboard.log("[THINKING] streaming Ollama tokens", "yellow")
        async for token in self.manager.stream_llm(messages):
            if not first_token_seen:
                first_token_seen = True
                self.dashboard.set_metric(t_first_token=time.perf_counter() - llm_started)
                self.dashboard.log("[LLM] first token received", "bold green")

            full_reply += token
            self.dashboard.set_metric(last_assistant_text=full_reply)
            for sentence in chunker.push(token):
                await tts_pipeline.enqueue(sentence)

        leftover = chunker.flush()
        if leftover:
            await tts_pipeline.enqueue(leftover)

        await tts_pipeline.finish()
        self._append_history("assistant", clean_for_tts(full_reply, self.config.tts_max_chars * 2))
        self.dashboard.log(f"[LLM] {display_arabic(full_reply.strip())}", "bold white")

        await asyncio.to_thread(self.audio_player.wait_until_idle)

    @staticmethod
    def _turn_answer_policy() -> str:
        return (
            "قواعد هذه الإجابة تحديداً: حافظ على نفس نبرة مستشار سند: عامية بيضاء شامية، شبابية، محترمة، ومباشرة. "
            "أجب باختصار شديد لأن الرد صوتي: جملة أو جملتين، وثلاث جمل كحد أقصى. "
            "لا تستخدم Markdown. لا ترشح أكثر من 3 كتب إلا إذا طلب المستخدم أكثر. "
            "في أي رد متعلق بالكتب، تحدث بشكل طبيعي ومحادثة حية، واذكر عنوان الكتاب وتصنيفه وموقعه على الرف من نتائج FAISS أو السياق المتاح. "
            "لا تستخدم قالب الحقول الجامد مثل: العنوان، التصنيف، الموقع. "
            "رشح من نتائج FAISS/فهرس المكتبة أولاً. لا تقل إن كتاباً متوفر في مكتبتنا إلا إذا كان في نتائج الفهرس. "
            "إذا سأل المستخدم عن كتاب غير موجود في الفهرس، قل إنه غير متاح حالياً في مكتبتنا. "
            "إذا ذكرت كتاباً من خارج الفهرس، صرّح بأنه اقتراح من خارج مكتبتنا. "
            "إذا كانت رسالة المستخدم تحية فقط، رد بتحية لطيفة واسأله عن مجال القراءة الذي يفضله."
        )

    def _append_history(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        system = self.history[0]
        rest = self.history[1:]
        if len(rest) > self.config.max_history_messages:
            rest = rest[-self.config.max_history_messages :]
        self.history = [system] + rest


async def async_main() -> None:
    config = Config.from_env()
    orchestrator = Orchestrator(config)
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, orchestrator.stop_event.set)
        except NotImplementedError:
            pass

    await orchestrator.run()


def main() -> None:
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
