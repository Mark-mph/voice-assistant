"""音效处理 — pedalboard 混响 + 压缩器"""

import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import miniaudio

logger = logging.getLogger(__name__)


class AudioEffects:
    """音频后处理链：压缩器 → 混响，营造"贾维斯"AI 感"""

    def __init__(
        self,
        enabled: bool = True,
        compressor: dict | None = None,
        reverb: dict | None = None,
    ):
        self.enabled = enabled

        self.compressor_config = compressor or {
            "threshold_db": -24,
            "ratio": 4,
            "attack_ms": 1,
            "release_ms": 100,
        }

        self.reverb_config = reverb or {
            "room_size": 0.3,
            "damping": 0.5,
            "wet_level": 0.15,
            "dry_level": 0.85,
            "width": 1.0,
        }

        self._board = None
        self._ffmpeg_path = self._find_ffmpeg()

    def _find_ffmpeg(self) -> str | None:
        """查找 ffmpeg 路径"""
        import shutil
        path = shutil.which("ffmpeg")
        if path:
            return path
        # 常见安装位置
        candidates = [
            Path("C:/ffmpeg/bin/ffmpeg.exe"),
            Path.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe",
            Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages" / "ffmpeg",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return None

    def _init_board(self):
        """初始化 pedalboard 效果链"""
        if self._board is not None:
            return

        from pedalboard import Pedalboard, Compressor, Reverb

        comp = Compressor(
            threshold_db=self.compressor_config["threshold_db"],
            ratio=self.compressor_config["ratio"],
            attack_ms=self.compressor_config["attack_ms"],
            release_ms=self.compressor_config["release_ms"],
        )

        rev = Reverb(
            room_size=self.reverb_config["room_size"],
            damping=self.reverb_config["damping"],
            wet_level=self.reverb_config["wet_level"],
            dry_level=self.reverb_config["dry_level"],
            width=self.reverb_config["width"],
        )

        self._board = Pedalboard([comp, rev])
        logger.debug("音效链初始化: Compressor → Reverb")

    def process(self, mp3_bytes: bytes) -> bytes:
        """对 MP3 音频应用音效，返回处理后的 MP3"""
        if not self.enabled:
            return mp3_bytes

        try:
            self._init_board()

            # 1. 解码 MP3 → float32 numpy array
            decoded = miniaudio.decode(mp3_bytes)
            sample_rate = decoded.sample_rate
            nchannels = decoded.nchannels

            samples = np.array(decoded.samples, dtype=np.float32)
            max_val = np.max(np.abs(samples))
            if max_val > 1.0:
                samples = samples / 32768.0

            if nchannels > 1:
                samples = samples.reshape(-1, nchannels)
            else:
                samples = samples.reshape(-1, 1)

            # 2. pedalboard 要求 (channels, samples)
            samples_t = samples.T

            # 3. 应用效果
            processed = self._board.process(samples_t, sample_rate)

            # 4. 转回 (samples, channels)
            processed = processed.T
            if processed.shape[1] == 1:
                processed = processed.flatten()

            # 5. 限制幅度
            processed = np.clip(processed, -1.0, 1.0)

            # 6. 转回 int16
            processed_int16 = (processed * 32767.0).astype(np.int16)
            raw_pcm = processed_int16.tobytes()

            # 7. 编码为 MP3（通过 ffmpeg 或 miniaudio）
            if self._ffmpeg_path:
                return self._encode_mp3_ffmpeg(raw_pcm, sample_rate, 1 if processed.ndim == 1 else processed.shape[1])
            else:
                # 没有 ffmpeg 时返回 WAV format（miniaudio 原生支持）
                logger.debug("无 ffmpeg，跳过效果处理")
                return mp3_bytes

        except ImportError:
            logger.debug("pedalboard 未安装，跳过效果处理")
            return mp3_bytes
        except Exception as e:
            logger.error(f"音效处理失败: {e}，使用原始音频")
            return mp3_bytes

    def _encode_mp3_ffmpeg(self, raw_pcm: bytes, sample_rate: int, channels: int) -> bytes:
        """通过 ffmpeg 将 PCM 编码为 MP3"""
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as fin, \
             tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fout:
            fin_path = fin.name
            fout_path = fout.name
            fin.write(raw_pcm)

        try:
            cmd = [
                self._ffmpeg_path, "-y",
                "-f", "s16le",
                "-ar", str(sample_rate),
                "-ac", str(channels),
                "-i", fin_path,
                "-b:a", "128k",
                "-f", "mp3",
                fout_path,
            ]
            subprocess.run(cmd, capture_output=True, timeout=15)
            return Path(fout_path).read_bytes()
        except Exception as e:
            logger.error(f"ffmpeg MP3 编码失败: {e}")
            return b""
        finally:
            Path(fin_path).unlink(missing_ok=True)
            Path(fout_path).unlink(missing_ok=True)
