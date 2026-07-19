"""语音活动检测 — Silero VAD 封装（线程安全，轻量回调 + 主循环消费）"""

import logging
import time
from collections import deque
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class VAD:
    """Silero VAD：检测语音活动"""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.25,
        min_speech_ms: int = 250,
        min_silence_ms: int = 800,
        speech_pad_ms: int = 400,
    ):
        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.min_speech_samples = int(sample_rate * min_speech_ms / 1000)
        self.min_silence_samples = int(sample_rate * min_silence_ms / 1000)
        self.speech_pad_samples = int(sample_rate * speech_pad_ms / 1000)

        self._model = None
        self._audio_buffer: list[np.ndarray] = []
        self._is_speech = False
        self._speech_start_idx = 0
        self._consecutive_silence = 0
        self._completed_utterances: list[np.ndarray] = []

    def load_model(self):
        """加载 Silero VAD 模型"""
        logger.info("Loading Silero VAD model...")
        from silero_vad import load_silero_vad
        self._model = load_silero_vad(onnx=True)
        logger.info("Silero VAD model ready")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def process(self, audio_chunk: np.ndarray) -> None:
        """
        轻量级回调 — 每 512 采样帧调用一次。
        在回调线程中执行，只做 VAD 推理和缓冲。
        """
        if not self.is_loaded:
            self.load_model()

        # 规范化: int16 → float32 [-1, 1]
        if audio_chunk.dtype == np.int16:
            chunk = audio_chunk.astype(np.float32) / 32768.0
        elif audio_chunk.dtype != np.float32:
            chunk = audio_chunk.astype(np.float32)
        else:
            chunk = audio_chunk
        chunk = chunk.flatten()

        # 只用最后 512 个采样
        if len(chunk) > 512:
            chunk = chunk[-512:]
        elif len(chunk) < 512:
            return

        # VAD 推理 - 兼容 silero-vad 新旧版本
        import torch
        if not isinstance(audio_chunk, torch.Tensor):
            t = torch.from_numpy(audio_chunk.copy()).float()
        else:
            t = audio_chunk.float()
        # 确保是 1D tensor
        t = t.view(-1)
        if len(t) > 512:
            t = t[-512:]
        elif len(t) < 512:
            return
        confidence = self._model(t, self.sample_rate).item()
        is_speech = confidence > self.speech_threshold

        if is_speech:
            self._consecutive_silence = 0
            self._audio_buffer.append(chunk)
            if not self._is_speech:
                self._is_speech = True
                self._speech_start_idx = len(self._audio_buffer)
                logger.debug(f"Speech start (conf={confidence:.2f})")
        else:
            if self._is_speech:
                self._consecutive_silence += len(chunk)
                self._audio_buffer.append(chunk)  # keep trailing silence
                if self._consecutive_silence >= self.min_silence_samples:
                    # Speech ended — create utterance
                    self._finalize_utterance()
            else:
                # Not speaking, discard silent audio to save memory
                pass

    def _finalize_utterance(self):
        """Finish current utterance and queue for processing."""
        if not self._is_speech or len(self._audio_buffer) == 0:
            return

        audio = np.concatenate(self._audio_buffer)
        total_dur = len(audio) / self.sample_rate

        if total_dur > self.min_speech_samples / self.sample_rate:
            logger.debug(f"Speech end: {total_dur:.2f}s ({len(audio)} samples)")
            self._completed_utterances.append(audio)
        else:
            logger.debug(f"Speech too short ({total_dur:.2f}s), dropped")

        self._audio_buffer.clear()
        self._is_speech = False
        self._consecutive_silence = 0
        self._speech_start_idx = 0

    def get_complete_utterance(self) -> Optional[np.ndarray]:
        """主循环调用 — 获取一个已完成的语音段（最旧的先出）"""
        if self._completed_utterances:
            return self._completed_utterances.pop(0)
        return None

    @property
    def is_speech(self) -> bool:
        return self._is_speech

    @property
    def has_speech_data(self) -> bool:
        return len(self._audio_buffer) > 0

    def reset(self):
        """重置所有状态"""
        self._is_speech = False
        self._consecutive_silence = 0
        self._speech_start_idx = 0
        self._audio_buffer.clear()
        self._completed_utterances.clear()
