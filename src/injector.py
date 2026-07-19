"""文本注入 — 通过剪贴板+键盘模拟注入 Claude Code 终端"""

import logging
import time
from typing import Optional

import win32clipboard
import win32con
import win32api
import win32gui

logger = logging.getLogger(__name__)


class Injector:
    """将文本注入 Claude Code 终端"""

    def __init__(
        self,
        window_title_pattern: str = "Claude Code",
        paste_delay_ms: int = 50,
        enter_delay_ms: int = 100,
    ):
        self.window_title_pattern = window_title_pattern
        self.paste_delay = paste_delay_ms / 1000.0
        self.enter_delay = enter_delay_ms / 1000.0
        self._saved_clipboard: Optional[str] = None

    def inject(self, text: str) -> bool:
        """将文本粘贴到 Claude Code 终端并发送"""
        if not text or not text.strip():
            return False

        text = text.strip()
        logger.info(f"注入文本: {text[:80]}...")

        # 1. 保存剪贴板
        self._save_clipboard()

        # 2. 设置剪贴板
        self._set_clipboard(text)

        # 3. 聚焦 Claude Code 窗口
        hwnd = self._find_claude_window()
        if hwnd:
            try:
                win32gui.SetForegroundWindow(hwnd)
                time.sleep(0.1)
            except Exception as e:
                logger.warning(f"无法聚焦窗口: {e}")

        # 4. 发送 Ctrl+V
        time.sleep(self.paste_delay)
        self._send_key_combo(win32con.VK_CONTROL, ord('V'))

        # 5. 发送 Enter
        time.sleep(self.enter_delay)
        self._send_key(win32con.VK_RETURN)

        # 6. 恢复剪贴板
        time.sleep(0.1)
        self._restore_clipboard()

        return True

    def _save_clipboard(self):
        """保存当前剪贴板内容"""
        try:
            win32clipboard.OpenClipboard()
            try:
                if win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_UNICODETEXT):
                    self._saved_clipboard = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
                else:
                    self._saved_clipboard = None
            except Exception:
                self._saved_clipboard = None
            win32clipboard.CloseClipboard()
        except Exception:
            self._saved_clipboard = None

    def _set_clipboard(self, text: str):
        """设置剪贴板内容"""
        try:
            win32clipboard.OpenClipboard()
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
            win32clipboard.CloseClipboard()
        except Exception as e:
            logger.error(f"设置剪贴板失败: {e}")

    def _restore_clipboard(self):
        """恢复原始剪贴板内容"""
        if self._saved_clipboard is not None:
            try:
                win32clipboard.OpenClipboard()
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardText(self._saved_clipboard, win32clipboard.CF_UNICODETEXT)
                win32clipboard.CloseClipboard()
            except Exception:
                pass
        self._saved_clipboard = None

    def _find_claude_window(self) -> Optional[int]:
        """查找 Claude Code 终端窗口"""
        result = []

        def enum_callback(hwnd, _):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title and self.window_title_pattern.lower() in title.lower():
                    result.append(hwnd)

        try:
            win32gui.EnumWindows(enum_callback, None)
        except Exception:
            pass

        if result:
            return result[0]

        logger.debug(f"未找到标题包含 '{self.window_title_pattern}' 的窗口")
        return None

    def _send_key(self, vk_code: int):
        """发送按键"""
        win32api.keybd_event(vk_code, 0, 0, 0)
        time.sleep(0.02)
        win32api.keybd_event(vk_code, 0, win32con.KEYEVENTF_KEYUP, 0)

    def _send_key_combo(self, modifier: int, key: int):
        """发送组合键 (Ctrl+Key)"""
        win32api.keybd_event(modifier, 0, 0, 0)
        time.sleep(0.02)
        win32api.keybd_event(key, 0, 0, 0)
        time.sleep(0.02)
        win32api.keybd_event(key, 0, win32con.KEYEVENTF_KEYUP, 0)
        time.sleep(0.02)
        win32api.keybd_event(modifier, 0, win32con.KEYEVENTF_KEYUP, 0)
