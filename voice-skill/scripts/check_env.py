#!/usr/bin/env python3
"""检查环境：验证所有依赖和模型"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "voice-skill"))

def check():
    print("=" * 50)
    print("语音对话 Skill — 环境检查")
    print("=" * 50)

    # 项目路径
    print(f"\n项目目录: {PROJECT_ROOT}")
    print(f"  exists: {PROJECT_ROOT.exists()}")

    kws_dir = PROJECT_ROOT / "voice-skill" / "models" / "kws"
    print(f"KWS 模型目录: {kws_dir}")
    print(f"  exists: {kws_dir.exists()}")
    if kws_dir.exists():
        for f in sorted(kws_dir.iterdir()):
            sz = f.stat().st_size if f.is_file() else "<DIR>"
            print(f"    {f.name} ({sz})")

    # Python 依赖
    print(f"\nPython: {sys.version}")
    packages = {
        "faster_whisper": "faster-whisper",
        "silero_vad": "silero-vad",
        "sherpa_onnx": "sherpa-onnx",
        "sounddevice": "sounddevice",
        "miniaudio": "miniaudio",
        "pedalboard": "pedalboard",
        "edge_tts": "edge-tts",
        "win32clipboard": "pywin32",
        "yaml": "pyyaml",
        "numpy": "numpy",
    }
    print("\n依赖检查:")
    for mod, pkg in packages.items():
        try:
            __import__(mod)
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [MISS] {pkg}")

    # CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\nCUDA: 可用")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
        else:
            print(f"\nCUDA: 不可用")
    except ImportError:
        print(f"\nPyTorch: 未安装")

    # ffmpeg
    import shutil
    ff = shutil.which("ffmpeg")
    print(f"\nffmpeg: {'找到: ' + ff if ff else '未安装（音效处理需要）'}")

    # 模块导入
    print("\n内部模块:")
    modules = [
        "config_loader", "audio_capture", "audio_playback",
        "vad", "wake_word", "stt", "state_machine",
        "session_monitor", "injector", "tts", "audio_effects",
        "memory_manager",
    ]
    for m in modules:
        try:
            __import__(f"src.{m}")
            print(f"  [OK] {m}")
        except Exception as e:
            print(f"  [ERR] {m}: {e}")

    print("\n" + "=" * 50)
    print("检查完成！")

if __name__ == "__main__":
    check()
