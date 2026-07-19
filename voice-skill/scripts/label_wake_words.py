#!/usr/bin/env python3
"""唤醒词数据标注 + 学习工具"""

import json, os, sys
from pathlib import Path
from datetime import datetime
from collections import Counter

ALL_LOG = Path.home() / '.claude' / 'projects' / 'wake_all.jsonl'
LABELS = Path.home() / '.claude' / 'projects' / 'wake_labels.jsonl'
WHITELIST = Path.home() / '.claude' / 'projects' / 'wake_whitelist.json'

def show_unlabeled():
    """Show untagged transcriptions for manual review."""
    if not ALL_LOG.exists():
        print("No data yet. Speak and use the voice assistant first.")
        return

    # Load existing labels
    labeled = set()
    if LABELS.exists():
        with open(LABELS, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    labeled.add(json.loads(line)['text'])

    # Show unlabeled
    records = []
    with open(ALL_LOG, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r['text'] and r['text'] not in labeled:
                    records.append(r)

    if not records:
        print("All transcriptions are labeled!")
        return

    counter = Counter(r['text'] for r in records)
    print(f"\nUnlabeled transcriptions ({len(records)} total, {len(counter)} unique):\n")
    for text, count in counter.most_common(30):
        print(f"  [{count}x] '{text}'")

    print(f"\nTo label: python label_wake_words.py label --text 'claude' --wake")
    print(f"         python label_wake_words.py label --text 'hello' --nowake")

def label(text, is_wake):
    """Label a transcription as wake word or not."""
    entry = {
        'text': text,
        'is_wake_word': is_wake,
        'timestamp': datetime.now().isoformat()
    }
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f"Labeled: '{text}' -> wake={is_wake}")

def build_whitelist():
    """Build whitelist from labeled data."""
    if not LABELS.exists():
        print("No labeled data yet. Label some transcriptions first.")
        return

    pos = []
    neg = []
    with open(LABELS, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r['is_wake_word']:
                    pos.append(r['text'])
                else:
                    neg.append(r['text'])

    wake_set = sorted(set(pos))
    not_wake_set = sorted(set(neg))

    whitelist = {
        'wake_patterns': wake_set,
        'ignore_patterns': not_wake_set,
        'updated': datetime.now().isoformat()
    }

    with open(WHITELIST, 'w', encoding='utf-8') as f:
        json.dump(whitelist, f, ensure_ascii=False, indent=2)

    print(f"\nWhitelist built:")
    print(f"  Wake patterns ({len(wake_set)}):")
    for w in wake_set:
        print(f"    + '{w}'")
    print(f"  Ignore patterns ({len(not_wake_set)}):")
    for w in not_wake_set:
        print(f"    - '{w}'")
    print(f"\nSaved to {WHITELIST}")

def stats():
    """Show learning statistics."""
    pos_count = 0
    neg_count = 0
    if LABELS.exists():
        with open(LABELS, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r['is_wake_word']:
                        pos_count += 1
                    else:
                        neg_count += 1

    all_count = 0
    if ALL_LOG.exists():
        with open(ALL_LOG, encoding='utf-8') as f:
            all_count = sum(1 for _ in f)

    print(f"\nLearning Statistics:")
    print(f"  Total transcriptions: {all_count}")
    print(f"  Labeled as wake:     {pos_count}")
    print(f"  Labeled as not wake: {neg_count}")
    print(f"  Labeled total:       {pos_count + neg_count}")
    print(f"  Unlabeled:           {max(0, all_count - pos_count - neg_count)}")

    if WHITELIST.exists():
        with open(WHITELIST, encoding='utf-8') as f:
            wl = json.load(f)
        print(f"\nWhitelist last updated: {wl.get('updated', 'unknown')}")
        print(f"  Wake patterns: {len(wl['wake_patterns'])}")
        print(f"  Ignore patterns: {len(wl['ignore_patterns'])}")

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Wake word learning tool')
    p.add_argument('action', choices=['show', 'label', 'build', 'stats'],
                   help='show=display unlabeled, label=tag a word, build=create whitelist, stats=summary')
    p.add_argument('--text', default='', help='Text to label')
    p.add_argument('--wake', action='store_true', help='Mark as valid wake word')
    p.add_argument('--nowake', action='store_true', help='Mark as NOT wake word')
    args = p.parse_args()

    if args.action == 'show':
        show_unlabeled()
    elif args.action == 'label':
        if not args.text:
            print("ERROR: --text required")
            sys.exit(1)
        is_wake = args.wake
        label(args.text, is_wake)
    elif args.action == 'build':
        build_whitelist()
    elif args.action == 'stats':
        stats()
