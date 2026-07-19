"""麦克风输入 — 基于 sounddevice 的音频捕获"""

import logging
import threading
from collections import deque
from typing import Optional, Callable

import numpy as np

logger = logging.getLogger(__name__)


class AudioCapture:
    """低延迟麦克风输入捕获"""

    def __init__(
        self,
        sample_rate: int = 16000,
        block_size: int = 512,
        device: Optional[int] = None,
        channels: int = 1,
    ):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.channels = channels

        self._stream = None
        self._buffer = deque(maxlen=500)  # 最多保留约16秒音频
        self._lock = threading.Lock()
        self._running = False
        self._callback: Optional[Callable] = None
        self._muted = False  # 静音标志

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def muted(self) -> bool:
        return self._muted

    @muted.setter
    def muted(self, value: bool):
        self._muted = value
        if value:
            with self._lock:
                self._buffer.clear()  # 清空残留音频

    def start(self):
        """打开麦克风流，开始捕获"""
        import sounddevice as sd

        if self._running:
            logger.warning("AudioCapture 已在运行")
            return

        def _callback(indata: np.ndarray, frames, time_info, status):
            if status:
                logger.warning(f"Audio status: {status}")
            # 静音时丢弃所有音频数据
            if self._muted:
                return
            data = indata.copy()
            if self.channels > 1:
                data = data.mean(axis=1, keepdims=True)
            with self._lock:
                self._buffer.append(data)
            if self._callback:
                self._callback(data, time_info)

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            device=self.device,
            channels=self.channels,
            dtype=np.int16,
            callback=_callback,
        )
        self._stream.start()
        self._running = True
        logger.info(f"麦克风已启动: {self.sample_rate}Hz, block={self.block_size}")

    def stop(self):
        """关闭麦克风流"""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("麦克风已关闭")

    def set_callback(self, callback: Optional[Callable]):
        """设置每帧回调"""
        self._callback = callback

    def read(self, duration_ms: float) -> Optional[np.ndarray]:
        """从缓冲中读取指定时长的音频作为 float32 [-1, 1]"""
        samples_needed = int(self.sample_rate * duration_ms / 1000)
        with self._lock:
            if not self._buffer:
                return None
            # 拼接缓冲中的帧
            frames = list(self._buffer)
            self._buffer.clear()
            audio = np.concatenate(frames, axis=0).flatten()
            if len(audio) < samples_needed:
                return audio.astype(np.float32) / 32768.0
            # 保留多余的部分
            remaining = audio[samples_needed:]
            audio = audio[:samples_needed]
            if len(remaining) > 0:
                self._buffer.append(remaining.reshape(-1, 1))
            return audio.astype(np.float32) / 32768.0

    def read_all(self) -> Optional[np.ndarray]:
        """读取缓冲中当前所有音频"""
        with self._lock:
            if not self._buffer:
                return None
            frames = list(self._buffer)
            self._buffer.clear()
            audio = np.concatenate(frames, axis=0).flatten()
            return audio.astype(np.float32) / 32768.0

    def get_buffer_duration_ms(self) -> float:
        """当前缓冲中的音频时长(毫秒)"""
        with self._lock:
            total_samples = sum(len(f) for f in self._buffer)
        return total_samples / self.sample_rate * 1000
