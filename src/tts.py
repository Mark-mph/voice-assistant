"""文字转语音 — Edge-TTS 合成 + 音效后处理"""

import asyncio
import io
import logging
import re
from typing import Optional, List

import edge_tts

logger = logging.getLogger(__name__)


class TextToSpeech:
    """Edge-TTS 语音合成"""

    def __init__(
        self,
        voice: str = "zh-CN-YunxiNeural",
        rate: str = "+0%",
        volume: str = "+0%",
        effects_pipeline=None,
    ):
        self.voice = voice
        self.rate = rate
        self.volume = volume
        self.effects = effects_pipeline  # AudioEffects 实例

    async def synthesize(self, text: str) -> Optional[bytes]:
        """将文本合成语音 MP3"""
        if not text or not text.strip():
            return None

        text = self._prepare_text(text)
        if not text:
            return None

        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=self.voice,
                rate=self.rate,
                volume=self.volume,
            )

            chunks: List[bytes] = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])

            if not chunks:
                return None

            mp3_data = b"".join(chunks)

            # 应用音效
            if self.effects:
                mp3_data = self.effects.process(mp3_data)

            return mp3_data

        except Exception as e:
            logger.error(f"TTS 合成失败: {e}")
            return None

    def synthesize_sync(self, text: str) -> Optional[bytes]:
        """同版本合成"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 在运行中的事件循环里，用 run_coroutine_threadsafe
                import concurrent.futures
                future = asyncio.run_coroutine_threadsafe(self.synthesize(text), loop)
                return future.result(timeout=30)
            else:
                return asyncio.run(self.synthesize(text))
        except RuntimeError:
            return asyncio.run(self.synthesize(text))

    def _prepare_text(self, text: str) -> str:
        """预处理文本，适合语音播报"""

        # 去掉代码块
        text = re.sub(r'```[\s\S]*?```', '', text)

        # 行内代码转提示
        text = re.sub(r'`([^`]+)`', r'\1', text)

        # Markdown 加粗/斜体
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'\*(.+?)\*', r'\1', text)
        text = re.sub(r'__(.+?)__', r'\1', text)
        text = re.sub(r'_(.+?)_', r'\1', text)

        # URL 替换
        text = re.sub(r'https?://\S+', '链接', text)

        # Markdown 列表符号
        text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)

        # 标题符号
        text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)

        # 引用符号
        text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)

        # 水平线
        text = re.sub(r'^[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)

        # 合并空行
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 多余空白
        text = re.sub(r' {2,}', ' ', text)

        return text.strip()
