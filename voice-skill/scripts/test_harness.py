#!/usr/bin/env python3
"""Voice Assistant Test Harness - validates core components without microphone."""

import os, sys, time, asyncio
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT))

def test_vad():
    """Test VAD with synthetic audio."""
    from src.vad import VAD
    vad = VAD(sample_rate=16000, min_speech_ms=150, min_silence_ms=600, speech_threshold=0.15)
    vad.load_model()

    # Generate synthetic speech-like signal
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    speech = (0.5 * np.sin(2*np.pi*200*t) + 0.3 * np.sin(2*np.pi*500*t) +
              0.2 * np.sin(2*np.pi*1000*t)).astype(np.float32)
    speech_int16 = (speech * 16000).astype(np.int16)

    # Feed speech chunks
    for i in range(0, len(speech_int16) - 512, 512):
        vad.process(speech_int16[i:i+512])

    # Feed silence to trigger utterance completion
    for i in range(int(1.5 * sr / 512)):
        vad.process(np.zeros(512, dtype=np.int16))

    utt = vad.get_complete_utterance()
    vad.reset()
    return utt is not None, len(utt) if utt is not None else 0

def test_kws():
    """Test KWS model loading."""
    from src.wake_word import WakeWordDetector
    kws_dir = PROJECT / 'models' / 'kws'
    if not kws_dir.exists():
        kws_dir = PROJECT / 'voice-skill' / 'models' / 'kws'
    detector = WakeWordDetector(model_dir=kws_dir, keywords='k l ou d @Claude', threshold=0.05)
    ok = detector.load()
    return ok

def test_tts():
    """Test TTS synthesis."""
    from src.tts import TextToSpeech
    tts = TextToSpeech(voice='zh-CN-YunxiNeural')
    try:
        mp3 = asyncio.run(tts.synthesize("语音助手测试"))
        return mp3 is not None and len(mp3) > 0
    except Exception:
        return False

def test_stt():
    """Test STT model loading."""
    from src.stt import SpeechToText
    stt = SpeechToText()
    return stt.load()

def main():
    print("=" * 50)
    print("VOICE ASSISTANT TEST HARNESS")
    print("=" * 50)

    tests = [
        ("VAD", test_vad),
        ("KWS (wake word)", test_kws),
        ("TTS (Edge-TTS)", test_tts),
        ("STT (faster-whisper)", test_stt),
    ]

    passed = 0
    for name, func in tests:
        try:
            print(f"\nTesting {name}...")
            result = func()
            if isinstance(result, tuple):
                ok, detail = result
                status = f"PASS ({detail} samples)" if ok else "FAIL"
            else:
                status = "PASS" if result else "FAIL"
            print(f"  {name}: {status}")
            if ok if isinstance(result, tuple) else result:
                passed += 1
        except Exception as e:
            print(f"  {name}: FAIL - {e}")

    print(f"\n{'='*50}")
    print(f"Results: {passed}/{len(tests)} tests passed")

if __name__ == '__main__':
    main()
