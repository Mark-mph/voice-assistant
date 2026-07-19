"""YAML 配置读取与验证"""

import yaml
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    block_size: int = 512
    mic_device: Optional[int] = None
    speaker_device: Optional[int] = None


@dataclass
class WakeWordConfig:
    model_name: str = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
    keywords: str = "h ei k l ao d @Hey Claude"
    threshold: float = 0.3
    score: float = 3.0
    provider: str = "cpu"


@dataclass
class VADConfig:
    speech_threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 500
    speech_pad_ms: int = 400


@dataclass
class STTConfig:
    model: str = "medium"
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "zh"
    beam_size: int = 5
    fallback_model: str = "small"


@dataclass
class TTSConfig:
    voice: str = "zh-CN-YunxiNeural"
    rate: str = "+0%"
    volume: str = "+0%"


@dataclass
class CompressorConfig:
    threshold_db: float = -24
    ratio: float = 4
    attack_ms: float = 1
    release_ms: float = 100


@dataclass
class ReverbConfig:
    room_size: float = 0.3
    damping: float = 0.5
    wet_level: float = 0.15
    dry_level: float = 0.85
    width: float = 1.0


@dataclass
class EffectsConfig:
    enabled: bool = True
    compressor: CompressorConfig = field(default_factory=CompressorConfig)
    reverb: ReverbConfig = field(default_factory=ReverbConfig)


@dataclass
class ConversationConfig:
    cooldown_seconds: int = 20
    exit_phrases: List[str] = field(default_factory=lambda: ["bye", "拜拜", "再见", "退下", "先这样", "拜"])
    max_active_duration: int = 600


@dataclass
class InjectionConfig:
    window_title_pattern: str = "Claude Code"
    paste_delay_ms: int = 50
    enter_delay_ms: int = 100


@dataclass
class MemoryConfig:
    enabled: bool = True
    auto_refine: bool = True
    max_context_facts: int = 5


@dataclass
class PathsConfig:
    models_dir: str = "./voice-skill/models"
    memory_dir: str = "./memory_store"
    pid_file: str = ".voice/voice_assistant.pid"
    log_file: str = ".voice/voice_assistant.log"

    def get_absolute(self, attr: str, project_root: Path) -> Path:
        """Resolve a relative path to absolute based on project_root."""
        raw = getattr(self, attr)
        p = Path(raw)
        if p.is_absolute():
            return p
        return project_root / p


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    effects: EffectsConfig = field(default_factory=EffectsConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def load_config(config_path: Optional[Path] = None, project_root: Optional[Path] = None) -> Config:
    """Load configuration from YAML file with defaults."""
    config = Config()

    if config_path is None:
        if project_root is None:
            project_root = Path(os.getcwd())
        config_path = project_root / "voice-skill" / "config.yaml"

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            return config

        # Parse nested config
        _update_dataclass(config.audio, data.get("audio", {}))
        _update_dataclass(config.wake_word, data.get("wake_word", {}))
        _update_dataclass(config.vad, data.get("vad", {}))
        _update_dataclass(config.stt, data.get("stt", {}))
        _update_dataclass(config.tts, data.get("tts", {}))
        _update_dataclass(config.conversation, data.get("conversation", {}))
        _update_dataclass(config.injection, data.get("injection", {}))
        _update_dataclass(config.memory, data.get("memory", {}))
        _update_dataclass(config.paths, data.get("paths", {}))

        # Effects sub-configs
        effects = data.get("effects", {})
        if effects:
            _update_dataclass(config.effects, {"enabled": effects.get("enabled", True)})
            if "compressor" in effects:
                _update_dataclass(config.effects.compressor, effects["compressor"])
            if "reverb" in effects:
                _update_dataclass(config.effects.reverb, effects["reverb"])

    return config


def _update_dataclass(obj, data: dict):
    """Update a dataclass instance from a dict, only for matching keys."""
    for key, value in data.items():
        if hasattr(obj, key):
            setattr(obj, key, value)
