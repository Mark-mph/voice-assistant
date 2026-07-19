"""扬声器输出 — 基于 sounddevice 的音频播放"""

import io
import logging
import threading
from typing import Optional

import numpy as np
import sounddevice as sd
import miniaudio

logger = logging.getLogger(__name__)


class AudioPlayback:
    """音频播放器"""

    def __init__(self, sample_rate: int = 24000, device: Optional[int] = None):
        self.sample_rate = sample_rate
        self.device = device
        self._playing = False
        self._done_event = threading.Event()
        self._lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        return self._playing

    def play(self, audio: np.ndarray, sample_rate: int = 24000, blocking: bool = False):
        """播放音频"""
        if audio is None or len(audio) == 0:
            logger.warning("空音频，跳过播放")
            return

        with self._lock:
            self._playing = True
            self._done_event.clear()

        # 重采样到支持的采样率（如果需要）
        orig_rate = sample_rate
        if sample_rate != self.sample_rate:
            audio = self._resample(audio, sample_rate, self.sample_rate)
            orig_rate = self.sample_rate

        try:
            sd.play(audio, samplerate=orig_rate, device=self.device, blocking=blocking)
            if blocking:
                sd.wait()
                with self._lock:
                    self._playing = False
                    self._done_event.set()
            else:
                threading.Thread(target=self._wait_finish, daemon=True).start()
                logger.debug(f"开始播放: {len(audio) / orig_rate:.2f}s")
        except Exception as e:
            logger.error(f"播放失败: {e}")
            with self._lock:
                self._playing = False
                self._done_event.set()

    def _wait_finish(self):
        """后台等待播放完成"""
        try:
            sd.wait()
        except Exception:
            pass
        with self._lock:
            self._playing = False
            self._done_event.set()
        logger.debug("播放完成")

    def wait_done(self, timeout: Optional[float] = None) -> bool:
        """等待播放完成"""
        return self._done_event.wait(timeout=timeout)

    def play_mp3_bytes(self, mp3_bytes: bytes):
        """Decode MP3 and play."""
        try:
            decoded = miniaudio.decode(mp3_bytes)
            samples = np.array(decoded.samples, dtype=np.float32)

            max_val = np.max(np.abs(samples))
            if max_val > 1.0:
                samples = samples / 32768.0

            # Keep as flat 1D mono (or interleaved stereo)
            if decoded.nchannels > 1:
                samples = samples.reshape(-1, decoded.nchannels)
            else:
                samples = samples.flatten()

            self.play(samples, sample_rate=decoded.sample_rate)

        except Exception as e:
            logger.error(f"MP3 playback failed: {e}")

    def stop(self):
        """停止播放"""
        try:
            sd.stop()
        except Exception:
            pass
        with self._lock:
            self._playing = False
            self._done_event.set()

    def _resample(self, audio: np.ndarray, orig_rate: int, target_rate: int) -> np.ndarray:
        """简易线性重采样"""
        if orig_rate == target_rate:
            return audio
        duration = len(audio) / orig_rate
        target_samples = int(duration * target_rate)
        indices = np.linspace(0, len(audio) - 1, target_samples)
        return np.interp(indices, np.arange(len(audio)), audio)
