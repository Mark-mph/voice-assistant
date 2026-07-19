"""JSONL 会话监控 — 捕获 Claude Code 的回复文本"""

import json
import logging
import os
from pathlib import Path
from typing import Optional, List, Set

logger = logging.getLogger(__name__)


class SessionMonitor:
    """监控 Claude Code 会话 JSONL 文件，捕获助手文本回复"""

    def __init__(self, project_path: Optional[Path] = None):
        self.project_path = str(project_path or Path(os.getcwd()))
        self.jsonl_path: Optional[Path] = None
        self._last_position: int = 0
        self._seen_uuids: Set[str] = set()
        self._session_id: Optional[str] = None
        self._init_done = False

    def init(self) -> bool:
        """初始化：找到当前会话的 JSONL 文件"""
        if self._init_done and self.jsonl_path and self.jsonl_path.exists():
            return True

        try:
            self.jsonl_path = self._find_current_session()
            if self.jsonl_path and self.jsonl_path.exists():
                self._last_position = self.jsonl_path.stat().st_size
                logger.info(f"Session monitor ready: {self.jsonl_path}")
                self._init_done = True
                return True
            else:
                logger.debug("Session JSONL not found yet")
                return False
        except Exception as e:
            logger.error(f"Session monitor init error: {e}")
            return False

    def _find_current_session(self) -> Optional[Path]:
        """查找当前 Claude Code 会话的 JSONL 文件"""
        sessions_dir = Path.home() / ".claude" / "sessions"
        projects_dir = Path.home() / ".claude" / "projects"

        # Step 1: find session ID matching our project cwd
        if sessions_dir.exists():
            for sf in sorted(
                sessions_dir.glob("*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ):
                try:
                    data = json.loads(sf.read_text(encoding="utf-8"))
                    if data.get("cwd") == self.project_path:
                        self._session_id = data.get("sessionId")
                        break
                except (json.JSONDecodeError, KeyError):
                    continue

        # Step 2: search for the session JSONL in ALL project subdirs
        if self._session_id and projects_dir.exists():
            for pd in projects_dir.iterdir():
                if pd.is_dir():
                    jf = pd / f"{self._session_id}.jsonl"
                    if jf.exists():
                        return jf

        # Step 3: fallback - newest JSONL in any project dir
        if projects_dir.exists():
            best = None
            best_mtime = 0
            for pd in projects_dir.iterdir():
                if pd.is_dir():
                    for jf in pd.glob("*.jsonl"):
                        mt = jf.stat().st_mtime
                        if mt > best_mtime:
                            best_mtime = mt
                            best = jf
            return best

        return None

    def poll(self) -> List[str]:
        """轮询：返回新的助手文本回复列表"""
        if not self._init_done:
            if not self.init():
                return []

        results = []

        try:
            if not self.jsonl_path or not self.jsonl_path.exists():
                self._init_done = False
                if not self.init():
                    return []

            current_size = self.jsonl_path.stat().st_size

            if current_size < self._last_position:
                self._last_position = 0
                self._seen_uuids.clear()

            if current_size <= self._last_position:
                return []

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
            logger.error(f"Poll error: {e}")

        return results

    def _extract_text(self, record: dict) -> Optional[str]:
        """从 assistant 记录中提取可播报文本"""
        if record.get("type") != "assistant":
            return None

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

        return " ".join(text_parts).strip() or None

    def reset(self):
        """重置监控器状态"""
        self._last_position = 0
        self._seen_uuids.clear()
        self._init_done = False
        self.jsonl_path = None
        self._session_id = None
