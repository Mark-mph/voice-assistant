#!/usr/bin/env python3
"""依赖安装脚本 — 检测环境并安装所需包"""

import subprocess
import sys
import importlib


def check_cuda():
    """检查 CUDA 是否可用"""
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"[OK] CUDA 可用: {torch.version.cuda}")
            print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[OK] 显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
        else:
            print("[WARN] CUDA 不可用，STT 将使用 CPU")
        return cuda_available
    except ImportError:
        print("[WARN] PyTorch 未安装，STT 将使用 CPU")
        return False


def check_imports():
    """验证所有依赖"""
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

    all_ok = True
    for module, package in packages.items():
        try:
            importlib.import_module(module)
            print(f"[OK] {package}")
        except ImportError:
            print(f"[MISS] {package}")
            all_ok = False

    # ffmpeg 检查（可选）
    import shutil
    if shutil.which("ffmpeg"):
        print("[OK] ffmpeg (系统)")
    else:
        print("[WARN] ffmpeg 未安装（音效处理回退到原始音频）")

    return all_ok


def install_deps():
    """安装依赖"""
    deps = [
        "faster-whisper",
        "silero-vad",
        "sherpa-onnx",
        "sounddevice",
        "miniaudio",
        "pedalboard",
        "pyyaml",
    ]

    print("正在安装依赖...")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade"] + deps
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("[OK] 所有依赖安装成功")
    else:
        print(f"[ERR] 安装失败:\n{result.stderr[-500:]}")
        return False
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="语音 Skill 依赖安装器")
    parser.add_argument("--check", action="store_true", help="仅检查，不安装")
    args = parser.parse_args()

    if args.check:
        ok = check_imports()
        check_cuda()
        sys.exit(0 if ok else 1)

    if not install_deps():
        sys.exit(1)

    print("\n--- 验证 ---")
    ok = check_imports()
    check_cuda()

    if ok:
        print("\n[OK] 环境就绪！")
    else:
        print("\n[ERR] 部分依赖缺失，请检查")
        sys.exit(1)
