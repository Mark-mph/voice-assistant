"""对话记忆管理 — 对话物化存储与上下文注入"""

import json
import logging
import time
from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime

logger = logging.getLogger(__name__)


class MemoryManager:
    """对话记忆管理器"""

    def __init__(self, memory_dir: Path, max_context_facts: int = 5):
        self.memory_dir = Path(memory_dir)
        self.max_context_facts = max_context_facts

        self.facts_file = self.memory_dir / "facts.jsonl"
        self.summaries_dir = self.memory_dir / "summaries"

        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.summaries_dir.mkdir(parents=True, exist_ok=True)

        # 当前对话轮的缓存
        self._current_round_user: List[str] = []
        self._current_round_assistant: List[str] = []

    def add_user_speech(self, text: str):
        """记录用户语音"""
        if text and text.strip():
            self._current_round_user.append(text.strip())

    def add_assistant_response(self, text: str):
        """记录助手回复"""
        if text and text.strip():
            self._current_round_assistant.append(text.strip())

    def save_round(self):
        """保存当前对话回合"""
        if not self._current_round_user and not self._current_round_assistant:
            return

        timestamp = datetime.now().isoformat()
        # 生成简短摘要
        summary = self._generate_summary()

        record = {
            "timestamp": timestamp,
            "summary": summary,
            "user": self._current_round_user.copy(),
            "assistant": self._current_round_assistant.copy(),
        }

        try:
            with open(self.facts_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(f"Memory saved: {summary[:50]}...")

            # 同时保存完整转录到 summaries 目录
            summary_file = self.summaries_dir / f"session_{timestamp.replace(':', '-')}.json"
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)

        except Exception as e:
            logger.error(f"记忆保存失败: {e}")

        # 清空当前轮
        self._current_round_user.clear()
        self._current_round_assistant.clear()

    def _generate_summary(self) -> str:
        """生成本轮对话的简短摘要"""
        # Phase 1: 取第一条用户输入和最后一条助手回复拼接
        user_first = self._current_round_user[0] if self._current_round_user else ""
        assistant_last = self._current_round_assistant[-1] if self._current_round_assistant else ""

        # 截断
        user_short = user_first[:60]
        assistant_short = assistant_last[:60]

        return f"Q: {user_short}... → A: {assistant_short}..."

    def get_context_for_new_round(self) -> Optional[str]:
        """为新对话获取上下文"""
        recent = self._get_recent_facts(self.max_context_facts)
        if not recent:
            return None

        context_parts = ["[语音对话记忆 - 近期重要内容]"]
        for i, fact in enumerate(recent):
            context_parts.append(f"{i + 1}. {fact['summary']}")

        return "\n".join(context_parts)

    def _get_recent_facts(self, n: int = 5) -> List[Dict]:
        """获取最近的 n 条记忆"""
        facts = []
        if not self.facts_file.exists():
            return facts

        try:
            with open(self.facts_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            facts.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue

            # 最新的在最后
            return facts[-n:]
        except Exception as e:
            logger.error(f"读取记忆失败: {e}")
            return []

    def inject_context_to_current_text(self, user_text: str) -> str:
        """如果需要，在用户输入前注入上下文"""
        context = self.get_context_for_new_round()
        if context:
            return f"{context}\n\n---\n[用户语音输入]: {user_text}"
        return user_text
