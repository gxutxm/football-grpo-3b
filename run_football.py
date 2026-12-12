"""
Stage 4: run both models on the football test set (football/questions.jsonl).

Usage:
  python run_football.py --pilot             # 1 question per type (6), into football/results_pilot/
  caffeinate -is python run_football.py      # all 48 questions, into football/results/
  caffeinate -is python run_football.py --models ours   # our GRPO model, after Colab training
  caffeinate -is python run_football.py --large --models base grpo ours   # 300 held-out questions

Same engine, decoding and model loading as the GSM8K run (core.py). Only the system prompt
and the token limit differ; both are recorded and locked like run_eval.py. Answers are scored
by football_scoring.py, the same checker the GRPO training rewards use. Safe to stop and
restart: saved questions are skipped.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import core
from football_scoring import SYSTEM_PROMPT, score  # same checker the GRPO rewards use

MAX_NEW_TOKENS = 1024  # tables need more working than GSM8K; the pilot checks this is enough


# ---------------------------------------------------------------- run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="first question of each type only")
    ap.add_argument("--large", action="store_true",
                    help="the 300-question held-out set (football/questions_large.jsonl)")
    ap.add_argument("--models", nargs="+", default=["base", "grpo"], choices=list(core.MODELS),
                    help="add 'ours' after the Colab adapter is in models/lora_main/")
    args = ap.parse_args()

    qfile = "football/questions_large.jsonl" if args.large else "football/questions.jsonl"
    qs = [json.loads(l) for l in open(qfile)]
    if args.pilot:
        seen, pilot = set(), []
        for q in qs:
            if q["type"] not in seen:
                seen.add(q["type"])
                pilot.append(q)
        qs = pilot
    out_dir = Path("football/results_pilot" if args.pilot
                   else "football/results_large" if args.large else "football/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    core.GEN_SETTINGS = {**core.GEN_SETTINGS, "max_new_tokens": MAX_NEW_TOKENS}
    device = core.pick_device()

    for name in args.models:
        path = out_dir / f"football_{name}.jsonl"
        cfg_path = out_dir / f"run_config_{name}.json"
        cfg = {"model_repo": core.MODELS[name], "adapter": core.ADAPTERS.get(name),
               "system_prompt": SYSTEM_PROMPT,
               "gen_settings": core.GEN_SETTINGS, "n_questions": len(qs)}
        if cfg_path.exists():
            old = json.loads(cfg_path.read_text())
            diff = [k for k in cfg if old.get(k) != cfg[k]]
            if diff:
                sys.exit(f"STOP: {cfg_path} was written with different settings ({diff}).")
        else:
            cfg_path.write_text(json.dumps({**cfg, "first_started_utc":
                                            datetime.now(timezone.utc).isoformat()}, indent=2))

        done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
        todo = [q for q in qs if q["id"] not in done]
        print(f"\n[{name}] {len(done)} saved, {len(todo)} to run -> {path}")
        if not todo:
            continue
        model, tok, _ = core.load_model(name, device)
        n_ok = 0
        for k, q in enumerate(todo, 1):
            r = core.generate_one(model, tok, q["prompt"], device, system_prompt=SYSTEM_PROMPT)
            s = score(r["response"], q)
            rec = {"id": q["id"], "type": q["type"], "kind": q["kind"], "model_name": name,
                   "time_utc": datetime.now(timezone.utc).isoformat(),
                   "reference": q["answer"], **s, **r}
            with open(path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            n_ok += s["correct_lenient"]
            print(f"[{name}] {k}/{len(todo)} {q['id']:<14} ref={q['answer']!s:<24} "
                  f"got={str(s['answer_text'])[:30]:<30} {'OK' if s['correct_lenient'] else 'X '} "
                  f"{s['extraction_method']:<17} {r['new_tokens']}tok"
                  f"{' LIMIT' if r['hit_token_limit'] else ''} | acc {n_ok}/{k}", flush=True)
        core.free_model(model, device)
    print(f"\nDone. Results in {out_dir}/")


if __name__ == "__main__":
    main()
