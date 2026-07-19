"""JSONL 会话监控 — 捕获 Claude Code 的回复文本"""

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional, List, Set

logger = logging.getLogger(__name__)


class SessionMonitor:
    """监控 Claude Code 会话 JSONL 文件，捕获助手文本回复"""

    def __init__(self, project_path: Optional[Path] = None):
        self.project_path = project_path or Path(os.getcwd())
        self.jsonl_path: Optional[Path] = None
        self._last_position: int = 0
        self._seen_uuids: Set[str] = set()
        self._last_file_size: int = 0
        self._session_id: Optional[str] = None
        self._init_done = False

    def init(self) -> bool:
        """初始化：找到当前会话的 JSONL 文件"""
        if self._init_done:
            return self.jsonl_path is not None

        try:
            self.jsonl_path = self._find_current_session()
            if self.jsonl_path and self.jsonl_path.exists():
                self._last_position = self.jsonl_path.stat().st_size
                self._last_file_size = self._last_position
                logger.info(f"会话监控就绪: {self.jsonl_path}")
                self._init_done = True
                return True
            else:
                logger.warning("未找到当前会话 JSONL")
                return False
        except Exception as e:
            logger.error(f"初始化会话监控失败: {e}")
            return False

    def _find_current_session(self) -> Optional[Path]:
        """查找当前 Claude Code 会话的 JSONL 文件"""
        # 方法1：从 sessions 目录找
        sessions_dir = Path.home() / ".claude" / "sessions"
        if sessions_dir.exists():
            session_files = sorted(
                sessions_dir.glob("*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for sf in session_files:
                try:
                    data = json.loads(sf.read_text(encoding="utf-8"))
                    if data.get("cwd") == str(self.project_path):
                        self._session_id = data.get("sessionId")
                        break
                except (json.JSONDecodeError, KeyError):
                    continue

        # 方法2：从 projects 目录找最新的
        sanitized = self._sanitize_path(str(self.project_path))
        projects_dir = Path.home() / ".claude" / "projects" / sanitized

        if projects_dir.exists():
            jsonl_files = sorted(
                projects_dir.glob("*.jsonl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for jf in jsonl_files:
                # 跳过 subagents 目录
                if "subagents" in str(jf):
                    continue
                if self._session_id and jf.stem == self._session_id:
                    return jf
                if not self._session_id:
                    return jf

        return None

    @staticmethod
    def _sanitize_path(path: str) -> str:
        """模拟 Claude Code 的路径清理"""
        cleaned = path.replace("\\", "-").replace(":", "")
        # 中文字符替换
        result = []
        for c in cleaned:
            if '一' <= c <= '鿿' or '぀' <= c <= 'ゟ' or '가' <= c <= '힯':
                result.append('-')
            else:
                result.append(c)
        return "".join(result)

    def poll(self) -> List[str]:
        """轮询：返回新的助手文本回复列表"""
        if not self._init_done:
            if not self.init():
                return []

        results = []

        try:
            # 检测文件轮转（Claude Code 重启）
            if not self.jsonl_path or not self.jsonl_path.exists():
                logger.info("JSONL 文件消失，尝试重新查找...")
                self._init_done = False
                if not self.init():
                    return []

            current_size = self.jsonl_path.stat().st_size

            # 文件被截断
            if current_size < self._last_position:
                logger.info("JSONL 文件被截断，重新读取")
                self._last_position = 0
                self._seen_uuids.clear()

            if current_size == self._last_position:
                return []  # 无新内容

            with open(self.jsonl_path, "r", encoding="utf-8") as f:
                f.seek(self._last_position)
                new_data = f.read()
                self._last_position = f.tell()

            if new_data:
                for line in new_data.strip().split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        text = self._extract_text(record)
                        if text:
                            results.append(text)
                    except json.JSONDecodeError:
                        continue

        except Exception as e:
            logger.error(f"轮询 JSONL 时出错: {e}")

        return results

    def _extract_text(self, record: dict) -> Optional[str]:
        """从 assistant 记录中提取可播报文本"""
        if record.get("type") != "assistant":
            return None

        # 检查是否已处理
        uuid = record.get("uuid", "")
        if uuid and uuid in self._seen_uuids:
            return None
        if uuid:
            self._seen_uuids.add(uuid)

        message = record.get("message", {})
        if message.get("role") != "assistant":
            return None

        content = message.get("content", [])
        if not isinstance(content, list):
            return None

        text_parts = []
        for block in content:
            if block.get("type") == "text":
                t = block.get("text", "").strip()
                if t:
                    text_parts.append(t)
            # 跳过 thinking 和 tool_use

        if not text_parts:
            return None

        result = " ".join(text_parts).strip()
        return result if result else None

    def get_pending_since_last_poll(self) -> List[str]:
        """获取自上次 poll 以来累积的所有文本"""
        return self.poll()

    def reset(self):
        """重置监控器状态"""
        self._last_position = 0
        self._seen_uuids.clear()
        self._init_done = False
        self.jsonl_path = None
        self._session_id = None
