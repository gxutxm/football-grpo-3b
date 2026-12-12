"""
Sensitivity check: rerun only the questions where either model hit the 512-token limit,
with a 1,024-token limit, for BOTH models. Everything else stays identical.

Run after analyze.py (which writes results/truncated_indices.json):
  caffeinate -is python rerun_truncated.py

Writes results/sensitivity_1024/gsm8k_<model>.jsonl and prints how the lenient accuracy on
the full set would change if these answers had been allowed 1,024 tokens.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from datasets import load_dataset

import core

core.GEN_SETTINGS = {**core.GEN_SETTINGS, "max_new_tokens": 1024}  # the only change

RES = Path("results")
OUT = RES / "sensitivity_1024"


def main():
    idx = json.loads((RES / "truncated_indices.json").read_text())
    print(f"{len(idx)} questions to rerun at max_new_tokens=1024")
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    device = core.pick_device()

    for name in ["base", "grpo"]:
        path = OUT / f"gsm8k_{name}.jsonl"
        done = {json.loads(l)["gsm8k_index"] for l in open(path)} if path.exists() else set()
        todo = [i for i in idx if i not in done]
        if not todo:
            continue
        model, tok, _ = core.load_model(name, device)
        for i in todo:
            row = ds[i]
            ref = row["answer"].split("####")[-1].strip()
            r = core.generate_one(model, tok, row["question"], device)
            s = core.score(r["response"], core.to_number(ref))
            rec = {"gsm8k_index": i, "model_name": name, "max_new_tokens": 1024,
                   "time_utc": datetime.now(timezone.utc).isoformat(),
                   "reference_answer": ref, **s, **r}
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{name}] q{i}: pred={s['predicted_answer']} ref={ref} "
                  f"{'OK' if s['correct_lenient'] else 'X '} {r['new_tokens']}tok"
                  f"{' STILL AT LIMIT' if r['hit_token_limit'] else ''}", flush=True)
        core.free_model(model, device)

    # effect on full-set accuracy
    print("\n=========== SENSITIVITY: 512 vs 1,024 tokens ===========")
    for name in ["base", "grpo"]:
        main_df = pd.read_json(RES / f"gsm8k_{name}.jsonl", lines=True).drop_duplicates("gsm8k_index")
        sens = pd.read_json(OUT / f"gsm8k_{name}.jsonl", lines=True).set_index("gsm8k_index")
        acc512 = main_df["correct_lenient"].mean()
        merged = main_df.set_index("gsm8k_index")["correct_lenient"].copy()
        merged.loc[sens.index] = sens["correct_lenient"]
        acc1024 = merged.mean()
        still = int(sens["hit_token_limit"].sum())
        print(f"{name}: {acc512:.1%} at 512 -> {acc1024:.1%} with the {len(sens)} reruns at 1,024 "
              f"({still} still hit the limit)")


if __name__ == "__main__":
    main()
