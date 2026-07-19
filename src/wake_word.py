"""唤醒词检测 — sherpa-onnx 关键词识别"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """sherpa-onnx 关键词检测器"""

    def __init__(
        self,
        model_dir: Path,
        keywords: str = "h ei k l ao d @Hey Claude",
        threshold: float = 0.3,
        score: float = 3.0,
        provider: str = "cpu",
        sample_rate: int = 16000,
    ):
        self.model_dir = Path(model_dir)
        self.keywords = keywords
        self.threshold = threshold
        self.keyword_score = score
        self.provider = provider
        self.sample_rate = sample_rate

        self._kws = None
        self._stream = None
        self._loaded = False

    def load(self) -> bool:
        """加载 KWS 模型并创建流"""
        try:
            from sherpa_onnx import KeywordSpotter, KeywordSpotterConfig, OnlineStream

            # 检查模型文件
            required = {
                "encoder": self.model_dir / "encoder-epoch-99-avg-1.onnx",
                "decoder": self.model_dir / "decoder-epoch-99-avg-1.onnx",
                "joiner": self.model_dir / "joiner-epoch-99-avg-1.onnx",
                "tokens": self.model_dir / "tokens.txt",
            }

            for name, path in required.items():
                if not path.exists():
                    logger.error(f"KWS 模型文件缺失: {path} ({name})")
                    return False

            # 写 keywords 文件（sherpa-onnx 需要）
            kw_file = self.model_dir / "keywords.txt"
            kw_file.write_text(self.keywords, encoding="utf-8")

            config = KeywordSpotterConfig(
                feat_dim=80,
                encoder=str(required["encoder"]),
                decoder=str(required["decoder"]),
                joiner=str(required["joiner"]),
                tokens=str(required["tokens"]),
                keywords_file=str(kw_file),
                keywords_score=self.keyword_score,
                keywords_threshold=self.threshold,
                num_threads=2,
                provider=self.provider,
            )

            self._kws = KeywordSpotter(config)
            self._stream = self._kws.create_stream()
            self._loaded = True
            logger.info(f"KWS 模型就绪: {self.keywords}")
            return True

        except Exception as e:
            logger.error(f"KWS 模型加载失败: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def detect(self, audio_chunk: np.ndarray) -> Optional[str]:
        """
        检测音频帧中是否包含关键词。

        返回检测到的关键词字符串，或 None。
        """
        if not self._loaded:
            return None

        # 规范化为 float32
        if audio_chunk.dtype != np.float32:
            audio_chunk = audio_chunk.astype(np.float32) / 32768.0
        audio_chunk = audio_chunk.flatten()

        if len(audio_chunk) == 0:
            return None

        self._stream.accept_waveform(self.sample_rate, audio_chunk)

        while self._kws.is_ready(self._stream):
            self._kws.decode(self._stream)

        result = self._kws.get_result(self._stream)
        if result:
            keyword = result.strip()
            logger.info(f"检测到唤醒词: '{keyword}'")
            return keyword

        return None

    def reset(self):
        """重置 KWS 流状态"""
        if self._loaded and self._kws:
            self._stream = self._kws.create_stream()
            logger.debug("KWS 流已重置")
