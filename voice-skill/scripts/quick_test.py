#!/usr/bin/env python3
"""快速测试工具 - 验证所有核心组件"""

import os, sys, time
from pathlib import Path

PROJECT = Path(r'C:\Users\辉呀1加1\Desktop\智能体语言对话功能')
sys.path.insert(0, str(PROJECT / 'voice-skill'))

def test_all():
    print("=" * 50)
    print("VOICE ASSISTANT QUICK TEST")
    print("=" * 50)

    # 1. Imports
    print("\n1. Testing imports...")
    try:
        from src.config_loader import load_config
        from src.vad import VAD
        from src.wake_word import WakeWordDetector
        from src.stt import SpeechToText
        from src.state_machine import StateMachine
        from src.session_monitor import SessionMonitor
        from src.injector import Injector
        from src.tts import TextToSpeech
        from src.audio_capture import AudioCapture
        from src.audio_playback import AudioPlayback
        from src.audio_effects import AudioEffects
        from src.memory_manager import MemoryManager
        print("   All 12 imports OK")
    except Exception as e:
        print(f"   FAIL: {e}")
        return False

    # 2. Config
    print("\n2. Testing config...")
    try:
        cfg = load_config(project_root=PROJECT)
        print(f"   Device: {cfg.stt.device}, Wake: {cfg.wake_word.keywords}")
    except Exception as e:
        print(f"   FAIL: {e}")
        return False

    # 3. VAD
    print("\n3. Testing VAD...")
    try:
        import numpy as np
        vad = VAD(sample_rate=16000)
        vad.load_model()
        vad.process(np.zeros(512, dtype=np.int16))
        print("   VAD OK")
    except Exception as e:
        print(f"   FAIL: {e}")
        return False

    # 4. KWS
    print("\n4. Testing KWS...")
    try:
        kws_dir = PROJECT / 'voice-skill' / 'models' / 'kws'
        kw = WakeWordDetector(model_dir=kws_dir, keywords='h ei k l d @Claude')
        kw.load()
        print("   KWS loaded")
    except Exception as e:
        print(f"   FAIL: {e}")

    # 5. STT (quick)
    print("\n5. Testing STT load...")
    try:
        stt = SpeechToText()
        stt.load()
        print("   STT loaded")
    except Exception as e:
        print(f"   FAIL: {e}")

    # 6. TTS
    print("\n6. Testing TTS...")
    try:
        import asyncio
        async def quick_tts():
            tts = TextToSpeech(voice='zh-CN-YunxiNeural')
            mp3 = await tts.synthesize("测试")
            return mp3 is not None and len(mp3) > 0
        ok = asyncio.run(quick_tts())
        print(f"   TTS {'OK' if ok else 'FAIL'}")
    except Exception as e:
        print(f"   FAIL: {e}")

    # 7. Session monitor
    print("\n7. Testing session monitor...")
    try:
        mon = SessionMonitor(project_path=PROJECT)
        mon.init()
        print(f"   Session: {'found' if mon.jsonl_path else 'not found'}")
    except Exception as e:
        print(f"   FAIL: {e}")

    # 8. Injector
    print("\n8. Testing injector...")
    try:
        inj = Injector()
        print("   Injector OK (not injecting)")
    except Exception as e:
        print(f"   FAIL: {e}")

    # 9. Audio capture
    print("\n9. Testing audio capture...")
    try:
        ac = AudioCapture(sample_rate=16000, block_size=512)
        print(f"   AudioCapture OK, muted={ac.muted}")
        ac.muted = True
        assert ac.muted == True
        ac.muted = False
        print("   Mute toggle OK")
    except Exception as e:
        print(f"   FAIL: {e}")

    print("\n" + "=" * 50)
    print("ALL TESTS COMPLETE")
    print("=" * 50)

if __name__ == '__main__':
    test_all()
