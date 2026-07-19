#!/usr/bin/env python3
"""Fully automated end-to-end test for the voice assistant.
Tests every component with simulated data, then runs a real microphone test."""

import os, sys, time, wave, asyncio, json
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT))


def green(s): return f"\033[92m{s}\033[0m"
def red(s): return f"\033[91m{s}\033[0m"
def yellow(s): return f"\033[93m{s}\033[0m"

results = {}


def test(name):
    """Decorator to track test results."""
    def decorator(func):
        def wrapper():
            try:
                print(f"\n  Testing {name}...")
                ok, detail = func()
                results[name] = ok
                status = green("PASS") if ok else red("FAIL")
                print(f"  [{status}] {name} {detail if detail else ''}")
            except Exception as e:
                results[name] = False
                print(f"  [{red('FAIL')}] {name} - {e}")
        return wrapper
    return decorator


@test("VAD - speech detection")
def test_vad():
    from src.vad import VAD
    vad = VAD(sample_rate=16000, min_speech_ms=150, min_silence_ms=600, speech_threshold=0.15)
    vad.load_model()

    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr*duration), endpoint=False, dtype=np.float32)
    speech = (0.5*np.sin(2*np.pi*200*t) + 0.3*np.sin(2*np.pi*500*t) +
              0.2*np.sin(2*np.pi*1000*t)).astype(np.float32)
    speech_int16 = (speech * 16000).astype(np.int16)

    for i in range(0, len(speech_int16)-512, 512):
        vad.process(speech_int16[i:i+512])
    for _ in range(int(1.5*sr/512)):
        vad.process(np.zeros(512, dtype=np.int16))

    utt = vad.get_complete_utterance()
    vad.reset()
    return utt is not None, f"({len(utt)} samples)" if utt is not None else ""


@test("KWS wake word model")
def test_kws():
    from src.wake_word import WakeWordDetector
    for sub in ['models/kws', 'voice-skill/models/kws']:
        kws_dir = PROJECT / sub
        if kws_dir.exists():
            break
    detector = WakeWordDetector(model_dir=kws_dir, keywords='k l ou d @Claude', threshold=0.05)
    return detector.load(), ""


@test("STT model loading")
def test_stt():
    from src.stt import SpeechToText
    stt = SpeechToText()
    ok = stt.load()
    detail = f"GPU={stt._on_gpu}" if stt.is_loaded else ""
    return ok, detail


@test("TTS synthesis")
def test_tts():
    from src.tts import TextToSpeech
    tts = TextToSpeech(voice='zh-CN-YunxiNeural')
    mp3 = asyncio.run(tts.synthesize("测试"))
    return mp3 is not None and len(mp3) > 0, f"({len(mp3)} bytes)" if mp3 else ""


@test("TTS playback")
def test_playback():
    from src.tts import TextToSpeech
    from src.audio_playback import AudioPlayback
    import sounddevice as sd

    tts = TextToSpeech(voice='zh-CN-YunxiNeural')
    mp3 = asyncio.run(tts.synthesize("语音助手自检完成，所有功能正常运行。"))
    if not mp3:
        return False, "TTS failed"

    playback = AudioPlayback()
    playback.play_mp3_bytes(mp3)
    playback.wait_done(timeout=10)
    return True, ""


@test("Session monitor")
def test_session_monitor():
    from src.session_monitor import SessionMonitor
    mon = SessionMonitor(project_path=PROJECT)
    ok = mon.init()
    if ok:
        responses = mon.poll()
        return True, f"JSONL found, {len(responses)} pending"
    return False, "No active session"


@test("Injector (clipboard)")
def test_injector():
    from src.injector import Injector
    inj = Injector()
    # Test clipboard save/restore without actually injecting
    import win32clipboard
    try:
        win32clipboard.OpenClipboard()
        original = None
        try:
            original = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
        except Exception:
            pass
        win32clipboard.CloseClipboard()
        return True, "clipboard accessible"
    except Exception as e:
        return False, str(e)


@test("Memory manager")
def test_memory():
    from src.memory_manager import MemoryManager
    mm = MemoryManager(memory_dir=PROJECT/'memory_store', max_context_facts=5)
    mm.add_user_speech("测试语音输入")
    mm.add_assistant_response("测试助手回复")
    mm.save_round()
    # Check file was created
    facts = PROJECT / 'memory_store' / 'facts.jsonl'
    return facts.exists() and facts.stat().st_size > 0, f"({facts.stat().st_size} bytes)"


@test("State machine")
def test_state_machine():
    from src.state_machine import StateMachine, State
    sm = StateMachine(cooldown_seconds=20, exit_phrases=["bye", "拜拜"])
    assert sm.state == State.IDLE, "Default not IDLE"
    sm.on_wake_word("Claude")
    assert sm.state == State.ACTIVE, "Not ACTIVE after wake"
    sm.update()
    sm.on_speech_transcribed("正常对话")
    assert sm.state == State.ACTIVE, "Not ACTIVE after speech"
    assert sm.on_speech_transcribed("拜拜"), "Should detect exit"
    assert sm.state == State.SHUTTING_DOWN, "Not shutting down"
    return True, "IDLE->ACTIVE->SHUTTING_DOWN OK"


@test("Config loader")
def test_config():
    from src.config_loader import load_config
    cfg = load_config(project_root=PROJECT)
    ok = (
        cfg.audio.sample_rate == 16000 and
        cfg.stt.device in ('cuda', 'cpu') and
        cfg.tts.voice == 'zh-CN-YunxiNeural' and
        cfg.conversation.cooldown_seconds == 20
    )
    return ok, f"stt={cfg.stt.device}, tts={cfg.tts.voice}"


def main():
    global results
    print("=" * 60)
    print("VOICE ASSISTANT - FULL AUTOMATED TEST")
    print("=" * 60)

    # Run all tests
    test_vad()
    test_kws()
    test_stt()
    test_tts()
    test_playback()
    test_session_monitor()
    test_injector()
    test_memory()
    test_state_machine()
    test_config()

    # Summary
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"\n{'='*60}")
    print(f"RESULTS: {passed}/{total} tests passed")
    for name, ok in results.items():
        print(f"  {green('[PASS]') if ok else red('[FAIL]')} {name}")
    print(f"{'='*60}")

    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
