"""语音助手主入口 - 所有组件的编排器"""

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
    """Voice assistant core class."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config(project_root=PROJECT_ROOT)
        self._running = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pending_actions: list = []

        # Components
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

        self._last_injected_text = ""
        self._last_spoken_texts: set = set()
        self._status_file = PROJECT_ROOT / ".voice" / "status.json"
        self._last_utterance_time = 0.0
        self._is_speaking = False  # 标记: TTS 正在播报，麦克风暂停输入
        self._mic_paused = False

    # ========== setup ==========
    def setup(self):
        logger.info("=" * 60)
        logger.info("Initializing voice assistant...")
        logger.info("=" * 60)
        cfg = self.config

        self.audio_capture = AudioCapture(
            sample_rate=cfg.audio.sample_rate,
            block_size=cfg.audio.block_size,
            device=cfg.audio.mic_device,
        )
        self.audio_playback = AudioPlayback(device=cfg.audio.speaker_device)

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

        self.tts = TextToSpeech(
            voice=cfg.tts.voice, rate=cfg.tts.rate,
            volume=cfg.tts.volume, effects_pipeline=self.audio_effects,
        )

        self.vad = VAD(
            sample_rate=cfg.audio.sample_rate,
            speech_threshold=0.15, min_speech_ms=150,
            min_silence_ms=600, speech_pad_ms=cfg.vad.speech_pad_ms,
        )

        kws_dir = cfg.paths.get_absolute("models_dir", PROJECT_ROOT) / "kws"
        self.wake_word = WakeWordDetector(
            model_dir=kws_dir, keywords=cfg.wake_word.keywords,
            threshold=0.05, score=cfg.wake_word.score,
            provider=cfg.wake_word.provider, sample_rate=cfg.audio.sample_rate,
        )

        self.stt = SpeechToText(
            model_size=cfg.stt.model, device=cfg.stt.device,
            compute_type=cfg.stt.compute_type, language=cfg.stt.language,
            beam_size=cfg.stt.beam_size, fallback_model=cfg.stt.fallback_model,
        )

        self.injector = Injector(
            window_title_pattern=cfg.injection.window_title_pattern,
            paste_delay_ms=cfg.injection.paste_delay_ms,
            enter_delay_ms=cfg.injection.enter_delay_ms,
        )

        self.session_monitor = SessionMonitor(project_path=PROJECT_ROOT)

        self.state_machine = StateMachine(
            cooldown_seconds=cfg.conversation.cooldown_seconds,
            exit_phrases=cfg.conversation.exit_phrases,
        )
        self.state_machine.set_callback(self._on_state_change)

        memory_dir = cfg.paths.get_absolute("memory_dir", PROJECT_ROOT)
        self.memory_manager = MemoryManager(
            memory_dir=memory_dir, max_context_facts=cfg.memory.max_context_facts,
        )

        logger.info("All components initialized")

    # ========== start / stop ==========
    def start(self):
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._load_models()

        self.audio_capture.set_callback(self._on_audio_frame)
        self.audio_capture.start()
        self._write_status("running")

        # 1. GPU 缺少 cublas64_12.dll，无法用于 STT 转录
        # 解决: 主模型直接用 CPU，tiny 唤醒词模型也在 CPU
        # 后续如果安装了 CUDA toolkit，可以改回 cuda
        logger.info("=" * 60)
        logger.info("Voice assistant ready! Say 'Claude' to wake up.")
        logger.info("(Main model on CPU - install CUDA toolkit for GPU speed)")
        logger.info("=" * 60)
        self._main_loop()

    def stop(self):
        logger.info("Shutting down...")
        self._running = False
        self._stop_event.set()
        if self.memory_manager:
            try:
                self.memory_manager.save_round()
            except Exception:
                pass
        if self.audio_capture:
            self.audio_capture.stop()
        if self.audio_playback:
            self.audio_playback.stop()
        if self.stt:
            self.stt.unload()
        self._write_status("stopped")
        logger.info("Voice assistant stopped")

    # ========== models ==========
    def _load_models(self):
        logger.info("Loading ML models...")
        self.vad.load_model()
        self.wake_word.load()
        self.stt.load()
        logger.info("All models loaded")

    # ========== audio callback ==========
    def _on_audio_frame(self, audio: "np.ndarray", time_info):
        # 硬件静音: TTS播放时丢弃所有音频
        if self._is_speaking:
            return
        try:
            self.vad.process(audio)
        except Exception:
            pass

    # ========== main loop ==========
    def _main_loop(self):
        logger.info("Main loop started")
        while self._running:
            try:
                self.state_machine.update()
                self._process_audio()

                # ALWAYS poll JSONL when conversation is active
                if self.state_machine.is_active() and self.session_monitor:
                    responses = self.session_monitor.poll()
                    for text in responses:
                        # 跳过非对话内容: 工具调用过程、系统消息、代码块等
                        if self._is_system_message(text):
                            continue
                        logger.info(f"Claude response: {text[:80]}...")
                        if self.memory_manager:
                            self.memory_manager.add_assistant_response(text)
                        # Auto-speak in background
                        self.state_machine.on_response_ready(text)
                        threading.Thread(target=self._speak, args=(text,), daemon=True).start()

                # Handle TTS queue from state machine
                if self.state_machine.wants_tts():
                    txt = self.state_machine.get_next_speech()
                    if txt:
                        threading.Thread(target=self._speak, args=(txt,), daemon=True).start()

                self._write_status("running")
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Loop error: {e}")

            self._stop_event.wait(0.2)

        self.stop()
        logger.info("Main loop exited")

    # ========== audio processing ==========
    def _process_audio(self):
        # Debounce: don't process too fast
        now = time.time()
        if now - self._last_utterance_time < 1.5:
            while self.vad.get_complete_utterance() is not None:
                pass
            return

        data = self.vad.get_complete_utterance()
        if data is None or len(data) < 16000 * 0.6:
            return
        self._last_utterance_time = now

        dur = len(data) / 16000
        st = self.state_machine.state
        logger.info(f"Utterance: {dur:.1f}s, state={st}")

        if st == State.IDLE:
            # --- Wake word detection ---
            # KWS first (fast, CPU)
            kw = self.wake_word.detect(data)
            if kw:
                logger.info(f"Wake word (KWS): {kw}")
                self.state_machine.on_wake_word(kw)
                self.vad.reset()
                return

            # Tiny Whisper fallback
            logger.info("Checking with tiny Whisper...")
            if self.stt.detect_wake_word(data):
                logger.info("Wake word detected!")
                self._last_utterance_time = time.time() + 10  # Long debounce after wake
                self.state_machine.on_wake_word("Claude")
                self.vad.reset()
            else:
                logger.info("No wake word found")

        elif st in (State.ACTIVE, State.COOLDOWN):
            # Only transcribe if actually in active conversation
            if dur < 0.8:
                return  # Skip very short utterances
            text = self.stt.transcribe(data, self.config.audio.sample_rate)
            if text and len(text.strip()) > 0:
                self.state_machine.on_speech_start()
                if self.state_machine.on_speech_transcribed(text):
                    self._speak_async("Bye, see you later.")
                    return
                self._handle_user_speech(text)
            else:
                logger.info(f"Empty transcription, skipping")

    # ========== speech handling ==========
    def _is_system_message(self, text: str) -> bool:
        """Filter out system/tool messages that shouldn't be spoken."""
        if not text:
            return True
        # Skip tool execution messages
        skip_patterns = [
            "Context", "TaskCreate", "TaskUpdate", "TaskList",
            "Bash", "Read", "Write", "Edit", "Glob", "Grep",
            "EnterPlanMode", "ExitPlanMode", "NotebookEdit",
            "WebFetch", "WebSearch", "Skill",
            "tool_use", "tool_result",
            "```",  # code blocks
            "=====",  # section headers from tool output
        ]
        for p in skip_patterns:
            if p in text:
                return True
        # Skip if it looks like structured data (JSON, long paths, etc)
        if text.startswith("{") or text.startswith("[") or text.startswith("C:"):
            return True
        return False

    def _handle_user_speech(self, text: str):
        if not text:
            return
        if self.memory_manager:
            self.memory_manager.add_user_speech(text)
        is_first = (self.state_machine.state == State.ACTIVE and not self._last_injected_text)
        if is_first and self.memory_manager:
            text = self.memory_manager.inject_context_to_current_text(text)
        ok = self.injector.inject(text)
        if ok:
            self._last_injected_text = text
            logger.info(f"Injected: {text}")
        else:
            logger.warning("Injection failed")

    def _speak_async(self, text: str):
        threading.Thread(target=self._speak, args=(text,), daemon=True).start()

    def _speak(self, text: str):
        if not text:
            return
        # 硬件级麦克风静音: 在TTS播放期间完全停止采集
        self.audio_capture.muted = True
        self.vad.reset()
        try:
            key = text[:100]
            if key in self._last_spoken_texts:
                return
            self._last_spoken_texts.add(key)
            if len(self._last_spoken_texts) > 50:
                self._last_spoken_texts.clear()
            try:
                logger.info(f"Speaking: {text[:80]}...")
                mp3 = self.tts.synthesize_sync(text)
                if mp3:
                    self.audio_playback.play_mp3_bytes(mp3)
                    self.audio_playback.wait_done(timeout=30)
                    self.state_machine.on_speaking_done()
            except Exception as e:
                logger.error(f"Speak error: {e}")
        finally:
            import time as _time
            _time.sleep(0.5)  # 等扬声器彻底静音
            self.vad.reset()
            self.audio_capture.muted = False  # 恢复麦克风

    # ========== callbacks ==========
    def _on_state_change(self, old_state, new_state, event):
        logger.info(f"State: {old_state} -> {new_state}")
        if new_state == State.IDLE:
            if self.memory_manager:
                self.memory_manager.save_round()
            self._last_injected_text = ""
        elif new_state == State.SHUTTING_DOWN:
            if self.memory_manager:
                self.memory_manager.save_round()
            t = threading.Thread(
                target=lambda: (self._speak("Bye, see you later."),
                                self.state_machine.on_shutdown_complete()),
                daemon=True,
            )
            t.start()

    def _write_status(self, status: str):
        try:
            self._status_file.parent.mkdir(parents=True, exist_ok=True)
            info = self.state_machine.get_state_info() if self.state_machine else {}
            info["status"] = status
            info["pid"] = os.getpid()
            info["timestamp"] = time.time()
            info["project"] = str(PROJECT_ROOT)
            with open(self._status_file, "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


# ========== entry point ==========
def main():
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

    pid_file = log_dir / "voice_assistant.pid"
    pid_file.write_text(str(os.getpid()))

    logger.info(f"PID: {os.getpid()}")
    logger.info(f"Project: {PROJECT_ROOT}")

    config = load_config(project_root=PROJECT_ROOT)
    assistant = VoiceAssistant(config)

    def handle_signal(sig, frame):
        logger.info(f"Signal {sig} received")
        assistant._running = False
        assistant._stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        assistant.setup()
        assistant.start()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt")
    except Exception as e:
        logger.error(f"Fatal: {e}")
        traceback.print_exc()
    finally:
        assistant.stop()
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
