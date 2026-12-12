"""
Stage 2: full GSM8K evaluation.

Runs every GSM8K test question through one or both models under the fixed rules
in core.py and saves one JSON line per answer. Safe to stop and restart: questions
already in the results file are skipped.

Usage:
  caffeinate -i python run_eval.py                 # base + grpo, all 1,319 questions
  caffeinate -i python run_eval.py --models ours --subset 300   # our model, forgetting check
  caffeinate -i python run_eval.py --models base   # one model only
  python run_eval.py --limit 3                     # quick test on 3 questions

`caffeinate -i` keeps the Mac awake while it runs. Keep the charger plugged in.
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from datasets import load_dataset

import core


def done_indices(path):
    """Indices already saved, so a restarted run continues where it stopped."""
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(json.loads(line)["gsm8k_index"])
    return done


def check_config(cfg_path, cfg):
    """Refuse to mix results produced under different rules into one file."""
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        keys = ["model_repo", "system_prompt", "gen_settings", "dtype", "indices"]
        diff = [k for k in keys if old.get(k) != cfg.get(k)]
        if diff:
            sys.exit(
                f"STOP: {cfg_path} was written with different settings ({', '.join(diff)}).\n"
                f"Use a new --out-dir, or delete the old results on purpose."
            )
    else:
        cfg_path.write_text(json.dumps(cfg, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base", "grpo"], choices=list(core.MODELS))
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (testing)")
    ap.add_argument("--subset", type=int, default=None,
                    help="fixed random subset of N questions (seed 42), e.g. 300 for the forgetting check")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.limit:
        out_dir = out_dir / f"test_limit{args.limit}"  # keep test runs out of the real results
    elif args.subset:
        out_dir = out_dir / f"subset{args.subset}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = core.pick_device()
    print(f"Device: {device} | torch {torch.__version__} | transformers {transformers.__version__}")

    ds = load_dataset("openai/gsm8k", "main", split="test")
    assert len(ds) == 1319, f"Expected 1319 GSM8K test questions, got {len(ds)}"
    indices = list(range(len(ds)))
    if args.limit:
        indices = indices[: args.limit]
    elif args.subset:
        import random
        indices = sorted(random.Random(42).sample(indices, args.subset))

    for name in args.models:
        res_path = out_dir / f"gsm8k_{name}.jsonl"
        cfg_path = out_dir / f"run_config_{name}.json"
        done = done_indices(res_path)
        todo = [i for i in indices if i not in done]
        print(f"\n[{name}] {len(done)} already saved, {len(todo)} to run -> {res_path}")
        if not todo:
            continue

        model, tok, load_s = core.load_model(name, device)
        cfg = {
            "model_name": name,
            "model_repo": core.MODELS[name],
            "model_commit": getattr(model.config, "_commit_hash", None),
            "system_prompt": core.SYSTEM_PROMPT,
            "gen_settings": core.GEN_SETTINGS,
            "dtype": "float16",
            "indices": f"subset{args.subset}-seed42" if args.subset else f"{indices[0]}-{indices[-1]}",
            "device": device,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "machine": platform.platform(),
            "first_started_utc": datetime.now(timezone.utc).isoformat(),
        }
        check_config(cfg_path, cfg)

        n_run = n_ok = 0
        t_start = time.perf_counter()
        for i in todo:
            row = ds[i]
            ref_text = row["answer"].split("####")[-1].strip()
            ref_num = core.to_number(ref_text)

            r = core.generate_one(model, tok, row["question"], device)
            s = core.score(r["response"], ref_num)
            rec = {
                "gsm8k_index": i,
                "model_name": name,
                "model_commit": cfg["model_commit"],
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "question": row["question"],
                "reference_answer": ref_text,
                "reference_number": ref_num,
                **s,
                **r,
            }
            with open(res_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

            n_run += 1
            n_ok += s["correct_lenient"]
            elapsed = time.perf_counter() - t_start
            eta_min = elapsed / n_run * (len(todo) - n_run) / 60
            flag = " LIMIT" if r["hit_token_limit"] else ""
            print(
                f"[{name}] {len(done) + n_run}/{len(indices)} q{i}: "
                f"pred={s['predicted_answer']} ref={ref_text} "
                f"{'OK ' if s['correct_lenient'] else 'X  '}{s['extraction_method']:<17} "
                f"{r['new_tokens']}tok {r['gen_seconds']}s{flag} | "
                f"run acc {n_ok}/{n_run} | ETA {eta_min:.0f} min",
                flush=True,
            )
        core.free_model(model, device)

    print(f"\nDone. Results in {out_dir}/")


if __name__ == "__main__":
    main()
