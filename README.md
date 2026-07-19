# Claude Code Chinese Voice Conversation Skill

AI-powered Chinese voice conversation assistant for Claude Code - speak naturally with Claude via microphone and hear responses through speakers.

## Architecture

```
[Microphone] -> VAD -> Wake Word -> STT -> Clipboard Injection -> Claude Code Terminal
                                                                      |
[Speaker] <- Audio Effects <- TTS <- JSONL Session Monitor <----------+
```

## Features

- **Voice Activity Detection (VAD)**: Silero VAD for speech/silence detection
- **Wake Word Detection**: sherpa-onnx KWS + tiny Whisper fallback, supports "Claude" and "克劳德"
- **Speech-to-Text (STT)**: faster-whisper medium/small, Chinese + English
- **Text-to-Speech (TTS)**: Edge-TTS zh-CN-YunxiNeural (professional male voice, Jarvis-like)
- **Claude Code Integration**: Clipboard injection + JSONL session monitoring for seamless context sharing
- **State Machine**: IDLE -> ACTIVE -> COOLDOWN -> IDLE (20s timeout, "bye" to exit)
- **Memory System**: Auto-saves conversation rounds
- **Audio Effects**: pedalboard compressor + reverb for AI voice ambience
- **Mic Mute**: Hardware-level microphone muting during TTS playback to prevent echo

## Quick Start

### Install Dependencies
```bash
pip install faster-whisper silero-vad sherpa-onnx sounddevice miniaudio pedalboard edge-tts pywin32 pyyaml numpy
# Also needs ffmpeg for audio effects
winget install Gyan.FFmpeg
```

### Launch
```powershell
cd voice-assistant
python voice-skill/src/main.py
```

### Usage
1. Wait for models to load (~15s first time)
2. Say **"Claude"** (English, best results) or **"克劳德"** (Chinese) to wake up
3. Speak freely - voice is injected into the SAME Claude Code terminal session
4. Claude's text responses are automatically spoken via TTS
5. Say **"bye"** / **"再见"** or stay silent 20 seconds to exit

## Project Structure

```
voice-skill/src/
├── main.py              # Orchestrator and entry point
├── state_machine.py     # IDLE/ACTIVE/COOLDOWN/SPEAKING states
├── audio_capture.py     # Microphone input (sounddevice)
├── audio_playback.py    # Speaker output (sounddevice + miniaudio)
├── wake_word.py         # Wake word detection (sherpa-onnx KWS)
├── vad.py               # Voice activity detection (Silero VAD)
├── stt.py               # Speech-to-text (faster-whisper)
├── tts.py               # Text-to-speech (Edge-TTS)
├── audio_effects.py     # Audio effects (pedalboard)
├── injector.py          # Clipboard injection (pywin32)
├── session_monitor.py   # JSONL response capture
├── memory_manager.py    # Conversation memory
└── config_loader.py     # YAML configuration
```

## Known Issues - Help Wanted

### 1. GPU Acceleration Broken
`cublas64_12.dll` missing. faster-whisper loads on GPU but fails at runtime, falling back to CPU (slow).
**Fix needed**: Install CUDA Toolkit 12.x or copy the DLL to torch lib directory.

### 2. Wake Word Detection Unreliable
tiny Whisper model has poor Chinese recognition. Often mishears "Claude" as "cloud"/"claud"/"alot"/etc. KWS model (sherpa-onnx) also unreliable for custom "Claude" phoneme sequence.
**Ideal fix**: Porcupine custom wake word model, or fine-tuned Chinese keyword spotter.

### 3. Echo/Loopback
TTS output from speakers picked up by mic. Current fix: mic muting during playback, but this blocks user interruption.
**Fix needed**: Acoustic Echo Cancellation (AEC) or headphone requirement.

### 4. Claude Code Skill Integration
`/voice start|stop|status` command incomplete. Currently requires manual PowerShell launch.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| VAD | Silero VAD (ONNX) |
| Wake Word | sherpa-onnx KWS + tiny Whisper |
| STT | faster-whisper |
| TTS | Edge-TTS (zh-CN-YunxiNeural) |
| Audio Effects | pedalboard |
| Audio I/O | sounddevice + miniaudio |
| Injection | pywin32 (clipboard + keyboard) |

## License

MIT - contributions welcome!
