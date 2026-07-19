#!/usr/bin/env python3
"""Voice assistant test tool - records wake word attempts and shows stats."""

import os, sys, json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent
LEARN_FILE = PROJECT_ROOT / "memory_store" / "wake_word_learn.jsonl"


def record(text: str, is_wake: bool):
    entry = {"timestamp": datetime.now().isoformat(), "text": text, "is_wake_word": is_wake}
    LEARN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LEARN_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def show_stats():
    if not LEARN_FILE.exists():
        print("No learning data yet")
        return
    pos, neg = [], []
    with open(LEARN_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                if e["is_wake_word"]:
                    pos.append(e["text"])
                else:
                    neg.append(e["text"])
    print(f"Valid wake words: {len(pos)}")
    print(f"False positives:  {len(neg)}")
    if pos:
        print("\nCorrect wake word detections:")
        for t in sorted(set(pos)):
            print(f"  + {t}")
    if neg:
        print("\nFalse positive detections:")
        for t in sorted(set(neg)):
            print(f"  - {t}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["record", "stats"])
    p.add_argument("--text", default="")
    p.add_argument("--wake", action="store_true")
    a = p.parse_args()
    if a.action == "record":
        record(a.text, a.wake)
        print(f"Recorded: '{a.text}' -> wake={a.wake}")
    elif a.action == "stats":
        show_stats()
