#!/usr/bin/env python3
"""模型下载脚本 — 下载 sherpa-onnx KWS 模型"""

import os
import sys
import urllib.request
import tarfile
import shutil
from pathlib import Path


KWS_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2"
)


def download_kws_model(models_dir: Path):
    """下载 sherpa-onnx KWS 模型"""
    kws_dir = models_dir / "kws"

    # 检查是否已存在
    required_files = ["encoder-epoch-99-avg-1.onnx", "decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.onnx", "tokens.txt"]
    if all((kws_dir / f).exists() for f in required_files):
        print(f"[OK] KWS 模型已存在: {kws_dir}")
        return True

    kws_dir.mkdir(parents=True, exist_ok=True)

    archive_path = kws_dir / "kws_model.tar.bz2"
    print(f"正在下载 KWS 模型...")
    print(f"URL: {KWS_MODEL_URL}")

    try:
        urllib.request.urlretrieve(KWS_MODEL_URL, archive_path)
        print(f"[OK] 下载完成: {archive_path}")
    except Exception as e:
        print(f"[ERR] 下载失败: {e}")
        print("[INFO] 请手动下载并解压到 voice-skill/models/kws/")
        return False

    # 解压
    print("正在解压...")
    try:
        with tarfile.open(archive_path, "r:bz2") as tar:
            # 先提取到临时目录
            extract_dir = kws_dir / "_temp"
            extract_dir.mkdir(exist_ok=True)
            tar.extractall(extract_dir)

            # 移动文件到 kws 目录
            for root, dirs, files in os.walk(extract_dir):
                for f in files:
                    src = Path(root) / f
                    dst = kws_dir / f
                    shutil.move(str(src), str(dst))

            shutil.rmtree(extract_dir)
        print(f"[OK] 解压完成: {kws_dir}")
    except Exception as e:
        print(f"[ERR] 解压失败: {e}")
        return False

    # 清理
    archive_path.unlink(missing_ok=True)

    # 验证
    for f in required_files:
        if not (kws_dir / f).exists():
            print(f"[ERR] 缺少文件: {f}")
            return False

    print(f"[OK] KWS 模型就绪")
    return True


def download_whisper_model():
    """faster-whisper 在首次使用时自动下载模型，此函数仅做提示"""
    print("[INFO] faster-whisper 模型将在首次使用时自动下载到 HuggingFace 缓存")


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    success = download_kws_model(models_dir)
    download_whisper_model()

    if success:
        print("\n[OK] 所有模型就绪")
    else:
        print("\n[WARN] 模型下载有问题，请检查")
        sys.exit(1)
