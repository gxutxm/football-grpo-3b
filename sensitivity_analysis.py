"""
Paired comparison with the 1,024-token reruns swapped in for the 45 truncated questions.

Usage:
  python sensitivity_analysis.py

Reads results/gsm8k_<model>.jsonl and results/sensitivity_1024/gsm8k_<model>.jsonl.
Writes results/sensitivity_paired.csv and prints accuracy, the discordant counts and
McNemar's exact test at 512 tokens (main result) and with the reruns (sensitivity).
"""

import math
from pathlib import Path

import pandas as pd

RES = Path("results")
MODELS = ["base", "grpo"]


def mcnemar_exact(b, c):
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def correctness(name, swap):
    main = (pd.read_json(RES / f"gsm8k_{name}.jsonl", lines=True)
            .drop_duplicates("gsm8k_index").set_index("gsm8k_index"))
    out = main[["correct_lenient", "correct_strict"]].copy()
    if swap:
        sens = pd.read_json(RES / "sensitivity_1024" / f"gsm8k_{name}.jsonl",
                            lines=True).set_index("gsm8k_index")
        out.loc[sens.index, "correct_lenient"] = sens["correct_lenient"]
        out.loc[sens.index, "correct_strict"] = sens["correct_strict"]
    return out.astype(bool)


def report(label, swap):
    b_ = correctness("base", swap)
    g_ = correctness("grpo", swap)
    rows = {}
    for kind in ["correct_lenient", "correct_strict"]:
        b, g = b_[kind], g_[kind]
        only_b, only_g = int((b & ~g).sum()), int((~b & g).sum())
        rows[kind] = (b.mean(), g.mean(), only_b, only_g, mcnemar_exact(only_b, only_g))
    print(f"\n{label}")
    for kind, (ab, ag, ob, og, p) in rows.items():
        name = "lenient" if kind == "correct_lenient" else "strict "
        print(f"  {name}: base {ab:.1%}  grpo {ag:.1%}  diff {ab - ag:+.1%} | "
              f"base-only {ob}, grpo-only {og} | McNemar exact p = {p:.4f}")
    return b_, g_


def main():
    report("MAIN RESULT (512 tokens, as fixed before the run)", swap=False)
    b_, g_ = report("SENSITIVITY (1,024 tokens for the 45 truncated questions)", swap=True)
    pd.DataFrame({
        "base_lenient": b_["correct_lenient"], "grpo_lenient": g_["correct_lenient"],
        "base_strict": b_["correct_strict"], "grpo_strict": g_["correct_strict"],
    }).to_csv(RES / "sensitivity_paired.csv")
    print("\nWritten: results/sensitivity_paired.csv")


if __name__ == "__main__":
    main()
