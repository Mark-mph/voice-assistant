"""状态机 — 语音对话的状态管理"""

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class State(Enum):
    IDLE = auto()            # 待机：仅监听唤醒词
    ACTIVE = auto()          # 活跃：完整对话模式
    COOLDOWN = auto()        # 冷却：静默计时中
    SHUTTING_DOWN = auto()   # 关闭中：告别后回IDLE
    SPEAKING = auto()        # 播报中：TTS播放（ACTIVE的子状态）


@dataclass
class StateEvent:
    """状态事件"""
    type: str
    source: str
    data: Optional[dict] = None


class StateMachine:
    """语音对话状态机"""

    def __init__(self, cooldown_seconds: int = 20, exit_phrases: list = None):
        self.cooldown_seconds = cooldown_seconds
        self.exit_phrases = exit_phrases or ["bye", "拜拜", "再见", "退下", "先这样", "拜"]

        self._state = State.IDLE
        self._previous_state = State.IDLE
        self._state_start_time = time.time()
        self._silence_start: Optional[float] = None
        self._cooldown_deadline: Optional[float] = None
        self._speaking_queue: list = []  # TTS等待队列

        # 事件回调
        self._on_state_change: Optional[Callable] = None

    @property
    def state(self) -> State:
        return self._state

    def set_callback(self, callback: Callable):
        """状态变化回调: callback(old_state, new_state, event)"""
        self._on_state_change = callback

    # ========== 事件处理 ==========

    def on_wake_word(self, keyword: str):
        """检测到唤醒词"""
        if self._state == State.IDLE:
            self._transition(State.ACTIVE, StateEvent("wake_word", "kws", {"keyword": keyword}))
            logger.info("🔔 唤醒！进入 ACTIVE")

    def on_speech_start(self):
        """语音开始"""
        if self._state == State.COOLDOWN:
            self._transition(State.ACTIVE, StateEvent("speech_start", "vad"))
            logger.info("🗣 检测到语音，回到 ACTIVE")
        elif self._state == State.ACTIVE:
            self._silence_start = None
            self._cooldown_deadline = None

    def on_speech_end(self):
        """语音结束（VAD 检测到静默）"""
        if self._state == State.ACTIVE:
            self._silence_start = time.time()
            # 短暂静默后进入 COOLDOWN
            # 这里先记录，在主循环中通过 update() 处理

    def on_speech_transcribed(self, text: str) -> bool:
        """语音转写完成，检查是否为退出短语"""
        if self._state in (State.ACTIVE, State.COOLDOWN):
            lowered = text.lower().strip()
            for phrase in self.exit_phrases:
                if phrase in lowered:
                    self._transition(State.SHUTTING_DOWN, StateEvent("exit_phrase", "stt", {"text": text}))
                    logger.info(f"👋 检测到退出短语: '{text}'")
                    return True
        return False

    def on_response_ready(self, text: str):
        """Claude 回复就绪，准备播报"""
        if self._state in (State.ACTIVE, State.COOLDOWN, State.SPEAKING):
            self._speaking_queue.append(text)
            if self._state != State.SPEAKING:
                self._transition(State.SPEAKING, StateEvent("response_ready", "monitor", {"text": text}))

    def on_speaking_done(self):
        """播报完成"""
        if self._state == State.SPEAKING:
            if self._speaking_queue:
                self._speaking_queue.pop(0)
            if self._speaking_queue:
                # 还有等待的，继续播放
                pass
            else:
                # 回到 ACTIVE
                self._silence_start = time.time()
                self._transition(State.ACTIVE, StateEvent("speaking_done", "tts"))

    def on_shutdown_complete(self):
        """告别播报完成"""
        if self._state == State.SHUTTING_DOWN:
            self._transition(State.IDLE, StateEvent("shutdown_complete", "state_machine"))
            logger.info("👋 回到 IDLE")

    def on_error(self, error: str):
        """错误处理"""
        logger.error(f"状态机错误: {error}")
        # 出错时回到 IDLE
        if self._state != State.IDLE:
            self._transition(State.IDLE, StateEvent("error", "state_machine", {"error": error}))

    def update(self):
        """主循环更新 — 处理计时器"""
        now = time.time()

        # ACTIVE 静默检测
        if self._state == State.ACTIVE and self._silence_start:
            if now - self._silence_start > 2.0:  # 2秒静默
                self._cooldown_deadline = now + self.cooldown_seconds
                self._silence_start = None
                self._transition(State.COOLDOWN, StateEvent("silence_timeout", "vad"))
                logger.info(f"⏳ 进入 COOLDOWN（{self.cooldown_seconds}s 倒计时）")

        # COOLDOWN 超时
        if self._state == State.COOLDOWN and self._cooldown_deadline:
            if now >= self._cooldown_deadline:
                self._transition(State.IDLE, StateEvent("cooldown_expired", "timer"))
                logger.info("⏰ 冷却超时，进入 IDLE")

    def get_next_speech(self) -> Optional[str]:
        """获取下一个待播报文本"""
        return self._speaking_queue[0] if self._speaking_queue else None

    def has_pending_speech(self) -> bool:
        return len(self._speaking_queue) > 1

    def wants_tts(self) -> bool:
        """是否需要 TTS 播报"""
        return self._state == State.SPEAKING and len(self._speaking_queue) > 0

    def should_listen(self) -> bool:
        """是否应该听语音"""
        return self._state in (State.ACTIVE, State.COOLDOWN)

    def should_wake_check(self) -> bool:
        """是否应该检测唤醒词"""
        return self._state == State.IDLE

    def is_active(self) -> bool:
        return self._state in (State.ACTIVE, State.COOLDOWN, State.SPEAKING)

    # ========== 内部 ==========

    def _transition(self, new_state: State, event: StateEvent):
        old = self._state
        if old == new_state:
            return

        self._previous_state = old
        self._state = new_state
        self._state_start_time = time.time()

        # 清理对应状态
        if new_state == State.IDLE:
            self._silence_start = None
            self._cooldown_deadline = None
            self._speaking_queue.clear()

        logger.debug(f"状态: {old.name} → {new_state.name} ({event.type})")

        if self._on_state_change:
            try:
                self._on_state_change(old, new_state, event)
            except Exception as e:
                logger.error(f"状态回调异常: {e}")

    def get_state_info(self) -> dict:
        """返回状态信息（用于 /voice status）"""
        info = {
            "state": self._state.name,
            "duration": time.time() - self._state_start_time,
            "pending_speech": len(self._speaking_queue),
        }
        if self._cooldown_deadline:
            info["cooldown_remaining"] = max(0, self._cooldown_deadline - time.time())
        return info
