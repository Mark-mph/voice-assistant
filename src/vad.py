"""语音活动检测 — Silero VAD 封装"""

import logging
import time
from collections import deque
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class VAD:
    """Silero VAD：检测语音活动"""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 500,
        speech_pad_ms: int = 400,
    ):
        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.min_speech_samples = int(sample_rate * min_speech_ms / 1000)
        self.min_silence_samples = int(sample_rate * min_silence_ms / 1000)
        self.speech_pad_samples = int(sample_rate * speech_pad_ms / 1000)

        self._model = None
        self._audio_buffer = deque(maxlen=int(sample_rate * 30))  # 最多30秒
        self._is_speech = False
        self._speech_start_time: Optional[float] = None
        self._last_speech_time: Optional[float] = None
        self._speech_segments: list = []  # (start_sample, end_sample) in global buffer coords
        self._global_sample_count = 0

    def load_model(self):
        """加载 Silero VAD 模型"""
        logger.info("正在加载 Silero VAD 模型...")
        from silero_vad import load_silero_vad

        self._model = load_silero_vad(onnx=True)
        logger.info("Silero VAD 模型就绪")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def process(self, audio_chunk: np.ndarray) -> Optional[dict]:
        """
        处理音频帧，返回语音活动事件。

        返回: {"type": "speech_start" | "speech_end" | "silence", ...} 或 None
        """
        if not self.is_loaded:
            self.load_model()

        # 规范化
        if audio_chunk.dtype != np.float32:
            audio_chunk = audio_chunk.astype(np.float32) / 32768.0
        audio_chunk = audio_chunk.flatten()

        if len(audio_chunk) < 512:
            return None  # 太短，跳过

        # VAD 推理 — 每次传入固定窗口
        confidence = self._model(audio_chunk, self.sample_rate).item()
        is_current_speech = confidence > self.speech_threshold

        event = None
        now = time.time()

        if is_current_speech and not self._is_speech:
            # 语音开始
            self._is_speech = True
            self._speech_start_time = now
            logger.debug(f"语音开始 (conf={confidence:.2f})")
            event = {"type": "speech_start", "timestamp": now, "confidence": confidence}

        if is_current_speech:
            self._last_speech_time = now
            # 添加到语音缓冲
            self._audio_buffer.append(audio_chunk)
            self._global_sample_count += len(audio_chunk)

        if not is_current_speech and self._is_speech:
            # 检查静默时长
            if self._last_speech_time and (now - self._last_speech_time) > (self.min_silence_samples / self.sample_rate):
                # 静默足够长，标记语音结束
                self._is_speech = False
                duration = now - self._speech_start_time if self._speech_start_time else 0
                if duration > (self.min_speech_samples / self.sample_rate):
                    logger.debug(f"语音结束 (duration={duration:.2f}s)")
                    event = {
                        "type": "speech_end",
                        "timestamp": now,
                        "duration": duration,
                        "speech_data": self._get_speech_data(),
                    }
                else:
                    # 太短，丢弃
                    logger.debug(f"语音太短，丢弃 ({duration:.2f}s)")
                    self._clear_speech_buffer()
                self._speech_start_time = None

        return event

    def _get_speech_data(self) -> Optional[np.ndarray]:
        """获取当前语音段的音频"""
        if not self._audio_buffer:
            return None
        audio = np.concatenate(list(self._audio_buffer))
        return audio.flatten()

    def _clear_speech_buffer(self):
        self._audio_buffer.clear()

    def get_current_speech(self) -> Optional[np.ndarray]:
        """获取缓冲中的语音（用于实时获取）"""
        return self._get_speech_data()

    @property
    def is_speech(self) -> bool:
        return self._is_speech

    @property
    def has_speech_data(self) -> bool:
        return len(self._audio_buffer) > 0

    def reset(self):
        """重置 VAD 状态"""
        self._is_speech = False
        self._speech_start_time = None
        self._last_speech_time = None
        self._audio_buffer.clear()
        self._global_sample_count = 0
