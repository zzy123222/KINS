#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path

from llm_mech.data import load_math500, load_gsm8k, save_problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/pilot_problems.jsonl")
    ap.add_argument("--math500", type=int, default=200)
    ap.add_argument("--gsm8k", type=int, default=100)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    problems = []
    if args.math500:
        problems += load_math500(args.math500, args.seed)
    if args.gsm8k:
        problems += load_gsm8k(args.gsm8k, args.seed)
    save_problems(problems, args.out)
    print(f"Saved {len(problems)} problems -> {args.out}")

if __name__ == "__main__":
    main()
