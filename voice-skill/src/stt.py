"""Speech-to-text using faster-whisper (GPU-first, auto CPU fallback)."""

import logging
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class SpeechToText:
    """faster-whisper ASR."""

    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "zh",
        beam_size: int = 5,
        fallback_model: str = "small",
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.fallback_model = fallback_model

        self._model = None          # main STT model
        self._tiny_model = None     # tiny model for wake word
        self._loaded = False
        self._on_gpu = False

    # ---------- load ----------
    def load(self) -> bool:
        from faster_whisper import WhisperModel

        # 1. tiny model (CPU)
        logger.info("Loading tiny wake-word model (CPU)...")
        self._tiny_model = WhisperModel("tiny", device="cpu", compute_type="int8")

        # 2. main model - try GPU first, then CPU
        logger.info(f"Loading main model ({self.model_size})...")
        model = None
        on_gpu = False

        try:
            model = WhisperModel(self.model_size, device="cuda", compute_type=self.compute_type)
            _ = list(model.transcribe(np.zeros(16000, dtype=np.float32), language="zh", beam_size=1))
            on_gpu = True
            logger.info("Main model OK on GPU")
        except Exception as e:
            logger.warning(f"GPU unavailable: {e}")
            try:
                model = WhisperModel("small", device="cpu", compute_type="int8")
                _ = list(model.transcribe(np.zeros(16000, dtype=np.float32), language="zh", beam_size=1))
                on_gpu = False
                logger.info("Main model OK on CPU (small)")
            except Exception as e2:
                logger.error(f"CPU load failed: {e2}")
                model = None

        self._model = model
        self._on_gpu = on_gpu
        self._loaded = model is not None
        return self._loaded

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ---------- wake-word (tiny) ----------
    def detect_wake_word(self, audio: np.ndarray, sample_rate: int = 16000) -> bool:
        """Use tiny model to detect wake word."""
        if not self._loaded or self._tiny_model is None:
            return False
        x = self._prepare(audio, sample_rate)
        if x is None:
            return False

        try:
            # Try EN first - "Claude" is an English word recognized much better in English mode
            segs, _ = self._tiny_model.transcribe(
                x, language="en", beam_size=3,
                vad_filter=True, condition_on_previous_text=False,
                no_speech_threshold=0.6, without_timestamps=True,
            )
            text_en = " ".join(s.text.strip().lower() for s in segs).replace(" ", "")
            logger.info(f"Tiny(en): '{text_en}'")

            # Broad match: claude, cloud, claud, klod, klaud, etc
            en_wake = ('cl', 'kl', 'cloud', 'claude', 'claud', 'klod', 'klaud', 'clode', 'clawed', 'clod')
            if any(w in text_en for w in en_wake):
                logger.info(f"Wake word (EN): '{text_en}'")
                return True

            # Also try ZH mode for Chinese wake word "克劳德"
            segs2, _ = self._tiny_model.transcribe(
                x, language="zh", beam_size=3,
                vad_filter=True, condition_on_previous_text=False,
                no_speech_threshold=0.6, without_timestamps=True,
            )
            text_zh = " ".join(s.text.strip().lower() for s in segs2).replace(" ", "")
            logger.info(f"Tiny(zh): '{text_zh}'")

            zh_wake = ('克劳德', '克劳', '克劳得', '克老德', '柯劳德', '酷老德',
                       '克勞德', '可劳德', 'claude', 'cloud', '卡罗德')
            if any(w in text_zh for w in zh_wake):
                logger.info(f"Wake word (ZH): '{text_zh}'")
                return True

            return False
        except Exception as e:
            logger.error(f"detect_wake_word: {e}")
            return False

    # ---------- full transcription ----------
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        if not self._loaded or self._model is None:
            return None
        x = self._prepare(audio, sample_rate)
        if x is None:
            return None
        try:
            start = time.time()
            segs, _ = self._model.transcribe(
                x, language=self.language, task="transcribe",
                beam_size=self.beam_size, vad_filter=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            text = " ".join(s.text.strip() for s in segs).strip()
            if text:
                logger.info(f"Transcribed ({time.time()-start:.1f}s): {text}")
            return text or None
        except Exception as e:
            logger.error(f"transcribe: {e}")
            if self._on_gpu:
                self._switch_to_cpu()
                return self.transcribe(audio, sample_rate)
            return None

    # ---------- helpers ----------
    def _prepare(self, audio: np.ndarray, sr: int) -> Optional[np.ndarray]:
        if audio is None or len(audio) < sr * 0.3:
            return None
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 1.0:
                audio /= 32768.0
        return audio.flatten()

    def _switch_to_cpu(self):
        from faster_whisper import WhisperModel
        try:
            self._model = WhisperModel("small", device="cpu", compute_type="int8")
            self._on_gpu = False
            logger.info("Switched to CPU (small)")
        except Exception as e:
            logger.error(f"CPU switch failed: {e}")

    def unload(self):
        self._model = None
        self._tiny_model = None
        self._loaded = False
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
