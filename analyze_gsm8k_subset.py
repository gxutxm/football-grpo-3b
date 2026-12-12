"""
GSM8K forgetting check: the same 300 questions (seed 42) for all three models.

Usage:
  python analyze_gsm8k_subset.py      # after: run_eval.py --models ours --subset 300

Base and vishal's GRPO are NOT rerun: their answers to these 300 questions are taken from
their full 1,319-question runs (same code, same settings). GG's GRPO comes from
results/subset300/. Writes results/subset300/comparison.csv.
"""

import json
import math
import random
from itertools import combinations
from pathlib import Path

import pandas as pd

RES = Path("results")
LABEL = {"base": "Base (Qwen2.5-3B-Instruct)", "grpo": "vishal's GRPO", "ours": "GG's GRPO"}
IDX = sorted(random.Random(42).sample(range(1319), 300))  # identical to run_eval.py --subset 300


def mcnemar_exact(b, c):
    b, c = int(b), int(c)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def wilcoxon_p(x, y):
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(x, y).pvalue)
    except Exception:
        return float("nan")


def load(path):
    return pd.read_json(path, lines=True).drop_duplicates("gsm8k_index").set_index("gsm8k_index")


def main():
    runs = {"base": load(RES / "gsm8k_base.jsonl").loc[IDX],
            "grpo": load(RES / "gsm8k_grpo.jsonl").loc[IDX]}
    ours_path = RES / "subset300" / "gsm8k_ours.jsonl"
    if ours_path.exists():
        ours = load(ours_path)
        missing = sorted(set(IDX) - set(ours.index))
        if missing:
            raise SystemExit(f"GG's GRPO subset run is incomplete: {len(missing)} questions missing")
        runs["ours"] = ours.loc[IDX]
    else:
        print("(GG's GRPO not run yet: showing base and vishal's GRPO on the 300 questions)")

    rows = []
    print("================ GSM8K, 300-question subset (seed 42) ================")
    for m, df in runs.items():
        kl, ks = int(df["correct_lenient"].sum()), int(df["correct_strict"].sum())
        lo, hi = wilson(kl, 300)
        rows.append({"model": m, "label": LABEL[m], "acc_lenient": kl / 300, "ci_low": lo, "ci_high": hi,
                     "acc_strict": ks / 300, "tokens_median": df["new_tokens"].median(),
                     "hit_limit_pct": df["hit_token_limit"].mean()})
        print(f"{LABEL[m]:<28} lenient {kl/300:.1%} (95% CI {lo:.1%}-{hi:.1%})  strict {ks/300:.1%}  "
              f"median {df['new_tokens'].median():.0f} tokens  limit {df['hit_token_limit'].mean():.1%}")
    pd.DataFrame(rows).to_csv(RES / "subset300_comparison.csv", index=False)

    for kind in ["correct_lenient", "correct_strict"]:
        print(f"\nPAIRED ({kind.split('_')[1]})")
        for a, b in combinations(runs, 2):
            ca, cb = runs[a][kind].astype(bool), runs[b][kind].astype(bool)
            oa, ob = int((ca & ~cb).sum()), int((~ca & cb).sum())
            extra = (f"; length Wilcoxon p = {wilcoxon_p(runs[a]['new_tokens'], runs[b]['new_tokens']):.3g}"
                     if kind == "correct_lenient" else "")
            print(f"  {LABEL[a]} vs {LABEL[b]}: only {a} right {oa}, only {b} right {ob}, "
                  f"McNemar p = {mcnemar_exact(oa, ob):.3g}{extra}")

    print("\nANSWER FORMAT (share of answers)")
    fmt = pd.DataFrame({LABEL[m]: df["extraction_method"].value_counts(normalize=True)
                        for m, df in runs.items() if "extraction_method" in df})
    print(fmt.fillna(0).map(lambda v: f"{v:.1%}").to_string())


if __name__ == "__main__":
    main()
