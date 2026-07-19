"""唤醒词检测 — sherpa-onnx 关键词识别"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """sherpa-onnx 关键词检测器"""

    def __init__(
        self,
        model_dir: Path,
        keywords: str = "h ei k l d @Claude",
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
            from sherpa_onnx.keyword_spotter import KeywordSpotter

            enc_files = sorted(
                [p for p in self.model_dir.glob("encoder-epoch-99-avg-1*.onnx")
                 if "int8" not in p.name]
            )
            dec_files = sorted(
                [p for p in self.model_dir.glob("decoder-epoch-99-avg-1*.onnx")
                 if "int8" not in p.name]
            )
            joi_files = sorted(
                [p for p in self.model_dir.glob("joiner-epoch-99-avg-1*.onnx")
                 if "int8" not in p.name]
            )
            tok_file = self.model_dir / "tokens.txt"

            if not enc_files or not dec_files or not joi_files or not tok_file.exists():
                logger.error(f"KWS model files missing")
                return False

            # Write keywords file
            kw_file = self.model_dir / "keywords.txt"
            kw_file.write_text(self.keywords, encoding="utf-8")

            self._kws = KeywordSpotter(
                tokens=str(tok_file),
                encoder=str(enc_files[0]),
                decoder=str(dec_files[0]),
                joiner=str(joi_files[0]),
                keywords_file=str(kw_file),
                num_threads=2,
                sample_rate=self.sample_rate,
                feature_dim=80,
                max_active_paths=4,
                keywords_score=self.keyword_score,
                keywords_threshold=self.threshold,
                num_trailing_blanks=1,
                provider=self.provider,
                device=0,
            )

            self._stream = self._kws.create_stream()
            self._loaded = True
            logger.info(f"KWS model loaded: {self.keywords}")
            return True

        except Exception as e:
            logger.error(f"KWS model load failed: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def detect(self, audio_chunk: np.ndarray) -> Optional[str]:
        """检测音频帧中是否包含关键词。"""
        if not self._loaded:
            return None

        if audio_chunk.dtype != np.float32:
            audio_chunk = audio_chunk.astype(np.float32) / 32768.0
        audio_chunk = audio_chunk.flatten()

        if len(audio_chunk) == 0:
            return None

        self._stream.accept_waveform(self.sample_rate, audio_chunk)

        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)

        result = self._kws.get_result(self._stream)
        if result:
            keyword = result.strip()
            logger.info(f"Wake word detected: '{keyword}'")
            return keyword

        return None

    def reset(self):
        """重置 KWS 流"""
        if self._loaded and self._kws:
            self._stream = self._kws.create_stream()
