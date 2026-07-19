"""语音转文字 — faster-whisper GPU/CPU 封装"""

import logging
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class SpeechToText:
    """faster-whisper 语音识别"""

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

        self._model = None
        self._loaded = False

    def load(self) -> bool:
        """加载 Whisper 模型"""
        try:
            from faster_whisper import WhisperModel

            logger.info(f"加载 faster-whisper 模型: {self.model_size} on {self.device}")

            device = self.device
            compute_type = self.compute_type

            # 尝试 GPU 加载
            if device == "cuda":
                try:
                    self._model = WhisperModel(
                        self.model_size, device="cuda", compute_type=compute_type
                    )
                    logger.info(f"Whisper 模型在 GPU 上就绪")
                except Exception as e:
                    logger.warning(f"GPU 加载失败: {e}，回退到 CPU")
                    device = "cpu"
                    compute_type = "int8"

            if device != "cuda":
                self._model = WhisperModel(
                    self.fallback_model if self.model_size != self.fallback_model else self.model_size,
                    device="cpu",
                    compute_type="int8",
                )
                logger.info(f"Whisper 模型在 CPU 上就绪")

            self._loaded = True
            return True

        except Exception as e:
            logger.error(f"Whisper 模型加载失败: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        """
        转写音频到文本。

        返回转写文本，或 None。
        """
        if not self._loaded:
            logger.error("STT 模型未加载")
            return None

        if audio is None or len(audio) == 0:
            return None

        # 确保格式正确
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / 32768.0

        # 确保是 1D
        audio = audio.flatten()

        if len(audio) < sample_rate * 0.3:  # 少于 300ms
            logger.debug(f"音频太短 ({len(audio) / sample_rate:.2f}s)，跳过转录")
            return None

        try:
            start = time.time()
            segments, info = self._model.transcribe(
                audio,
                language=self.language,
                task="transcribe",
                beam_size=self.beam_size,
                vad_filter=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
            )

            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())

            result = " ".join(text_parts).strip()
            elapsed = time.time() - start

            if result:
                logger.info(f"转写 ({elapsed:.2f}s): {result}")
            else:
                logger.debug(f"转写无文本 ({elapsed:.2f}s)")

            return result

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error("GPU OOM！回退到 CPU")
                self._fallback_to_cpu()
                return self.transcribe(audio, sample_rate)
            else:
                logger.error(f"转写错误: {e}")
                return None
        except Exception as e:
            logger.error(f"转写异常: {e}")
            return None

    def _fallback_to_cpu(self):
        """OOM 时回退到 CPU"""
        try:
            from faster_whisper import WhisperModel
            import torch

            torch.cuda.empty_cache()
            self._model = WhisperModel(
                self.fallback_model, device="cpu", compute_type="int8"
            )
            logger.info("已回退到 CPU 模型")
        except Exception as e:
            logger.error(f"CPU 回退失败: {e}")

    def unload(self):
        """卸载模型释放显存"""
        if self._model:
            del self._model
            self._model = None
            self._loaded = False
            import torch
            torch.cuda.empty_cache()
            logger.info("STT 模型已卸载")
