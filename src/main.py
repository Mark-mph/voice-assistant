"""语音助手主入口 — 所有组件的编排器

启动命令: python -m voice_skill.src.main
          或从项目根目录: python voice-skill/src/main.py
"""

import asyncio
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

# 确保项目根目录在 path 中
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "voice-skill"))

from src.config_loader import load_config, Config
from src.audio_capture import AudioCapture
from src.audio_playback import AudioPlayback
from src.wake_word import WakeWordDetector
from src.vad import VAD
from src.stt import SpeechToText
from src.tts import TextToSpeech
from src.audio_effects import AudioEffects
from src.injector import Injector
from src.session_monitor import SessionMonitor
from src.state_machine import StateMachine, State
from src.memory_manager import MemoryManager

logger = logging.getLogger("voice_assistant")


class VoiceAssistant:
    """语音助手核心类"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config(project_root=PROJECT_ROOT)
        self._running = False
        self._stop_event = threading.Event()

        # 组件初始化（延迟加载模型）
        self.audio_capture: Optional[AudioCapture] = None
        self.audio_playback: Optional[AudioPlayback] = None
        self.wake_word: Optional[WakeWordDetector] = None
        self.vad: Optional[VAD] = None
        self.stt: Optional[SpeechToText] = None
        self.tts: Optional[TextToSpeech] = None
        self.audio_effects: Optional[AudioEffects] = None
        self.injector: Optional[Injector] = None
        self.session_monitor: Optional[SessionMonitor] = None
        self.state_machine: Optional[StateMachine] = None
        self.memory_manager: Optional[MemoryManager] = None

        # 对话状态
        self._last_injected_text: str = ""
        self._last_spoken_texts: set = set()  # 已播报的文本去重
        self._status_file = PROJECT_ROOT / ".voice" / "status.json"

    def setup(self):
        """初始化所有组件"""
        logger.info("=" * 60)
        logger.info("语音助手启动中...")
        logger.info("=" * 60)

        cfg = self.config

        # 音频 I/O
        self.audio_capture = AudioCapture(
            sample_rate=cfg.audio.sample_rate,
            block_size=cfg.audio.block_size,
            device=cfg.audio.mic_device,
        )
        self.audio_playback = AudioPlayback(
            device=cfg.audio.speaker_device,
        )

        # 音效
        self.audio_effects = AudioEffects(
            enabled=cfg.effects.enabled,
            compressor={
                "threshold_db": cfg.effects.compressor.threshold_db,
                "ratio": cfg.effects.compressor.ratio,
                "attack_ms": cfg.effects.compressor.attack_ms,
                "release_ms": cfg.effects.compressor.release_ms,
            },
            reverb={
                "room_size": cfg.effects.reverb.room_size,
                "damping": cfg.effects.reverb.damping,
                "wet_level": cfg.effects.reverb.wet_level,
                "dry_level": cfg.effects.reverb.dry_level,
                "width": cfg.effects.reverb.width,
            },
        )

        # TTS
        self.tts = TextToSpeech(
            voice=cfg.tts.voice,
            rate=cfg.tts.rate,
            volume=cfg.tts.volume,
            effects_pipeline=self.audio_effects,
        )

        # VAD
        self.vad = VAD(
            sample_rate=cfg.audio.sample_rate,
            speech_threshold=cfg.vad.speech_threshold,
            min_speech_ms=cfg.vad.min_speech_ms,
            min_silence_ms=cfg.vad.min_silence_ms,
            speech_pad_ms=cfg.vad.speech_pad_ms,
        )

        # 唤醒词（延迟加载）
        kws_dir = cfg.paths.get_absolute("models_dir", PROJECT_ROOT) / "kws"
        self.wake_word = WakeWordDetector(
            model_dir=kws_dir,
            keywords=cfg.wake_word.keywords,
            threshold=cfg.wake_word.threshold,
            score=cfg.wake_word.score,
            provider=cfg.wake_word.provider,
            sample_rate=cfg.audio.sample_rate,
        )

        # STT（延迟加载）
        self.stt = SpeechToText(
            model_size=cfg.stt.model,
            device=cfg.stt.device,
            compute_type=cfg.stt.compute_type,
            language=cfg.stt.language,
            beam_size=cfg.stt.beam_size,
            fallback_model=cfg.stt.fallback_model,
        )

        # 注入器
        self.injector = Injector(
            window_title_pattern=cfg.injection.window_title_pattern,
            paste_delay_ms=cfg.injection.paste_delay_ms,
            enter_delay_ms=cfg.injection.enter_delay_ms,
        )

        # 会话监控
        self.session_monitor = SessionMonitor(
            project_path=PROJECT_ROOT,
        )

        # 状态机
        self.state_machine = StateMachine(
            cooldown_seconds=cfg.conversation.cooldown_seconds,
            exit_phrases=cfg.conversation.exit_phrases,
        )
        self.state_machine.set_callback(self._on_state_change)

        # 记忆管理器
        memory_dir = cfg.paths.get_absolute("memory_dir", PROJECT_ROOT)
        self.memory_manager = MemoryManager(
            memory_dir=memory_dir,
            max_context_facts=cfg.memory.max_context_facts,
        )

        logger.info("所有组件初始化完成")

    def start(self):
        """启动语音助手"""
        if self._running:
            return

        self._running = True
        self._stop_event.clear()

        # 加载模型
        self._load_models()

        # 启动麦克风
        self.audio_capture.set_callback(self._on_audio_frame)
        self.audio_capture.start()

        # 写入 PID 和状态
        self._write_status("running")

        # 启动主循环
        logger.info("✅ 语音助手已启动！等待唤醒词 'Hey Claude'...")
        self._main_loop()

    def stop(self):
        """停止语音助手"""
        logger.info("正在关闭语音助手...")
        self._running = False
        self._stop_event.set()

        # 保存记忆
        if self.memory_manager:
            try:
                self.memory_manager.save_round()
            except Exception:
                pass

        # 停止音频
        if self.audio_capture:
            self.audio_capture.stop()
        if self.audio_playback:
            self.audio_playback.stop()

        # 卸载模型
        if self.stt:
            self.stt.unload()

        # 清理
        self._write_status("stopped")
        logger.info("👋 语音助手已关闭")

    def _load_models(self):
        """加载所有 ML 模型"""
        logger.info("加载 ML 模型...")

        # VAD（轻量，先加载）
        self.vad.load_model()

        # KWS（轻量，CPU上运行）
        if not self.wake_word.load():
            logger.warning("⚠️ 唤醒词模型加载失败！将无法检测 'Hey Claude'")

        # STT（重量级，GPU上运行）
        if not self.stt.load():
            logger.error("❌ STT 模型加载失败！语音识别不可用")

        logger.info("所有模型加载完成")

    def _on_audio_frame(self, audio: "np.ndarray", time_info):
        """音频帧回调 — 从麦克风线程调用"""
        try:
            now = time.time()

            # === IDLE 状态：VAD + 唤醒词 ===
            if self.state_machine.state == State.IDLE:
                event = self.vad.process(audio)
                if event and event["type"] == "speech_end":
                    # 有语音结束，检查是否为唤醒词
                    speech_data = event.get("speech_data")
                    if speech_data is not None and len(speech_data) > 0:
                        keyword = self.wake_word.detect(speech_data)
                        if keyword:
                            self.state_machine.on_wake_word(keyword)
                            self.vad.reset()

            # === ACTIVE / COOLDOWN 状态：VAD + STT ===
            elif self.state_machine.state in (State.ACTIVE, State.COOLDOWN):
                event = self.vad.process(audio)

                if event and event["type"] == "speech_start":
                    self.state_machine.on_speech_start()

                if event and event["type"] == "speech_end":
                    self.state_machine.on_speech_end()
                    # 转写语音
                    speech_data = event.get("speech_data")
                    if speech_data is not None and len(speech_data) > 16000 * 0.3:
                        text = self.stt.transcribe(speech_data, self.config.audio.sample_rate)
                        if text:
                            # 检查是否是退出短语
                            if self.state_machine.on_speech_transcribed(text):
                                # 播告别
                                self._speak_async("好的，下次见。")
                                return

                            # 注入到 Claude Code
                            self._handle_user_speech(text)

            # === SPEAKING 状态：收集但暂不处理 ===
            elif self.state_machine.state == State.SPEAKING:
                event = self.vad.process(audio)
                # 语音被暂存，等播报完再处理

            # === SHUTTING_DOWN：不处理 ===
            elif self.state_machine.state == State.SHUTTING_DOWN:
                pass

        except Exception as e:
            logger.error(f"音频帧处理异常: {e}")
            traceback.print_exc()

    def _handle_user_speech(self, text: str):
        """处理用户语音"""
        if not text:
            return

        # 记录到记忆
        if self.memory_manager:
            self.memory_manager.add_user_speech(text)

        # 首次对话注入记忆上下文
        is_first_in_round = (self.state_machine.state == State.ACTIVE and not self._last_injected_text)
        if is_first_in_round and self.memory_manager:
            text = self.memory_manager.inject_context_to_current_text(text)

        # 注入到终端
        success = self.injector.inject(text)
        if success:
            self._last_injected_text = text
            logger.info(f"✅ 已注入: {text}")
        else:
            logger.warning("⚠️ 注入失败")

    def _speak_async(self, text: str):
        """异步播报"""
        threading.Thread(target=self._speak, args=(text,), daemon=True).start()

    def _speak(self, text: str):
        """同步播报文本"""
        if not text:
            return

        # 去重
        key = text[:100]
        if key in self._last_spoken_texts:
            return
        self._last_spoken_texts.add(key)

        # 限制去重集合大小
        if len(self._last_spoken_texts) > 50:
            self._last_spoken_texts.clear()

        try:
            logger.info(f"🔊 播报: {text[:80]}...")
            mp3_data = self.tts.synthesize_sync(text)
            if mp3_data:
                self.audio_playback.play_mp3_bytes(mp3_data)
                self.audio_playback.wait_done(timeout=60)
                self.state_machine.on_speaking_done()
        except Exception as e:
            logger.error(f"播报失败: {e}")

    def _on_state_change(self, old_state: State, new_state: State, event):
        """状态变化回调"""
        logger.info(f"状态: {old_state.name} → {new_state.name}")

        if new_state == State.IDLE:
            # 保存对话轮
            if self.memory_manager:
                self.memory_manager.save_round()
            self._last_injected_text = ""

        elif new_state == State.SHUTTING_DOWN:
            # 先保存本轮记忆
            if self.memory_manager:
                self.memory_manager.save_round()
            # 播报告别（在 on_shutdown_complete 回调中会回到 IDLE）
            threading.Thread(
                target=lambda: (self._speak("好的，下次见。"), self.state_machine.on_shutdown_complete()),
                daemon=True,
            ).start()

    def _main_loop(self):
        """主循环 — 周期性任务"""
        logger.info("主循环启动")

        while self._running and not self._stop_event.is_set():
            try:
                # 1. 状态机更新（计时器）
                self.state_machine.update()

                # 2. 会话监控 — 捕获 Claude 回复
                if self.state_machine.is_active() and self.session_monitor:
                    responses = self.session_monitor.poll()
                    for text in responses:
                        if self.memory_manager:
                            self.memory_manager.add_assistant_response(text)
                        self.state_machine.on_response_ready(text)

                # 3. 处理 TTS 播报队列
                if self.state_machine.wants_tts():
                    next_text = self.state_machine.get_next_speech()
                    if next_text:
                        self._speak(next_text)

                # 4. 写状态文件
                self._write_status("running")

                # 5. 休眠
                time.sleep(0.1)

            except Exception as e:
                logger.error(f"主循环异常: {e}")
                traceback.print_exc()
                time.sleep(1)

        logger.info("主循环退出")

    def _write_status(self, status: str):
        """写入状态文件"""
        try:
            self._status_file.parent.mkdir(parents=True, exist_ok=True)
            state_info = self.state_machine.get_state_info() if self.state_machine else {}
            state_info["status"] = status
            state_info["pid"] = os.getpid()
            state_info["timestamp"] = time.time()
            state_info["project"] = str(PROJECT_ROOT)

            with open(self._status_file, "w", encoding="utf-8") as f:
                json.dump(state_info, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def main():
    """入口函数"""
    # 配置日志
    log_dir = PROJECT_ROOT / ".voice"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "voice_assistant.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    # PID 文件
    pid_file = log_dir / "voice_assistant.pid"
    pid_file.write_text(str(os.getpid()))

    logger.info(f"PID: {os.getpid()}")
    logger.info(f"项目目录: {PROJECT_ROOT}")
    logger.info(f"Python: {sys.version}")

    # 加载配置
    config = load_config(project_root=PROJECT_ROOT)

    # 创建助手
    assistant = VoiceAssistant(config)

    # 信号处理
    def signal_handler(sig, frame):
        logger.info(f"收到信号 {sig}")
        assistant.stop()
        pid_file.unlink(missing_ok=True)
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        assistant.setup()
        assistant.start()
    except KeyboardInterrupt:
        logger.info("收到键盘中断")
    except Exception as e:
        logger.error(f"启动失败: {e}")
        traceback.print_exc()
    finally:
        assistant.stop()
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
