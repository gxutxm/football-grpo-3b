"""
Football results: accuracy, per-type accuracy, answer length and time for every model run,
plus paired comparisons between models.

Usage:
  python analyze_football.py --pilot     # the 6-question trial (also prints every answer)
  python analyze_football.py             # the 48-question run
  python analyze_football.py --large     # the 300-question held-out run

Writes football/<results dir>/summary.csv and paired.csv.
"""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import pandas as pd

ORDER = ["base", "grpo", "ours"]
LABEL = {"base": "Base (Qwen2.5-3B-Instruct)", "grpo": "vishal's GRPO", "ours": "GG's GRPO"}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b, c):
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def wilcoxon_p(x, y):
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(x, y).pvalue)
    except Exception:
        return float("nan")  # pip install scipy for this test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--large", action="store_true", help="the 300-question held-out set")
    args = ap.parse_args()
    d = Path("football/results_pilot" if args.pilot
             else "football/results_large" if args.large else "football/results")

    runs = {}
    for m in ORDER:
        f = d / f"football_{m}.jsonl"
        if f.exists():
            df = pd.read_json(f, lines=True).drop_duplicates("id").set_index("id")
            runs[m] = df
    if not runs:
        raise SystemExit(f"No results in {d}/")

    rows = []
    for m, df in runs.items():
        n = len(df)
        kl, ks = int(df["correct_lenient"].sum()), int(df["correct_strict"].sum())
        lo, hi = wilson(kl, n)
        rows.append({"model": m, "n": n, "acc_lenient": kl / n, "ci_low": lo, "ci_high": hi,
                     "acc_strict": ks / n, "final_line_pct": (df["extraction_method"] == "final_answer_line").mean(),
                     "hit_limit_pct": df["hit_token_limit"].mean(),
                     "tokens_median": df["new_tokens"].median(), "seconds_median": df["gen_seconds"].median()})
    summ = pd.DataFrame(rows)
    summ.insert(1, "label", summ["model"].map(LABEL))
    summ.to_csv(d / "summary.csv", index=False)

    print(f"================ FOOTBALL RESULTS ({d}) ================")
    for _, r in summ.iterrows():
        print(f"\n{LABEL[r['model']]} (n={r['n']})")
        print(f"  Accuracy lenient : {r['acc_lenient']:.1%}  (95% CI {r['ci_low']:.1%}-{r['ci_high']:.1%})")
        print(f"  Accuracy strict  : {r['acc_strict']:.1%}")
        print(f"  Used final line  : {r['final_line_pct']:.1%}   hit token limit: {r['hit_limit_pct']:.1%}")
        print(f"  Median length    : {r['tokens_median']:.0f} tokens   median time: {r['seconds_median']:.2f}s")

    print("\nACCURACY BY QUESTION TYPE (lenient)")
    bt = pd.DataFrame({LABEL[m]: df.groupby("type")["correct_lenient"].mean() for m, df in runs.items()})
    print(bt.map(lambda v: f"{v:.0%}").to_string())

    common = sorted(set.intersection(*(set(df.index) for df in runs.values())))
    paired = pd.DataFrame({f"{m}_correct": runs[m].loc[common, "correct_lenient"] for m in runs})
    for m in runs:
        paired[f"{m}_tokens"] = runs[m].loc[common, "new_tokens"]
    paired.to_csv(d / "paired.csv")
    if len(runs) > 1:
        print(f"\nPAIRED COMPARISONS ({len(common)} shared questions)")
        for a, b in combinations(runs, 2):
            ca, cb = runs[a].loc[common, "correct_lenient"], runs[b].loc[common, "correct_lenient"]
            only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
            p_acc = mcnemar_exact(only_a, only_b)
            p_len = wilcoxon_p(runs[a].loc[common, "new_tokens"], runs[b].loc[common, "new_tokens"])
            p_t = wilcoxon_p(runs[a].loc[common, "gen_seconds"], runs[b].loc[common, "gen_seconds"])
            print(f"  {LABEL[a]} vs {LABEL[b]}: only {a} right {only_a}, only {b} right {only_b}, McNemar p = {p_acc:.3f}; "
                  f"length Wilcoxon p = {p_len:.3g}; time Wilcoxon p = {p_t:.3g}")
        if len(common) < 30:
            print("  (few questions: treat p-values as indicative only)")

    if args.pilot:
        print("\nEVERY ANSWER (check the grading by eye)")
        for qid in common:
            ref = runs[next(iter(runs))].loc[qid, "reference"]
            print(f"\n{qid}  reference: {ref}")
            for m, df in runs.items():
                r = df.loc[qid]
                print(f"  {m:<5} {'OK' if r['correct_lenient'] else 'X '} {r['extraction_method']:<17} "
                      f"{int(r['new_tokens'])}tok{' LIMIT' if r['hit_token_limit'] else ''}  "
                      f"answer: {str(r['answer_text'])[:70]}")


if __name__ == "__main__":
    main()
