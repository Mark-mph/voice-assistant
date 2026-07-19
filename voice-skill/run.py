#!/usr/bin/env python3
"""快速启动脚本 — 语音对话 Skill"""
import sys
from pathlib import Path

# 项目根目录固定为脚本所在目录的上级
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "voice-skill"))

from voice_skill.src.main import main

if __name__ == "__main__":
    main()
