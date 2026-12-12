"""
Figures for the report. Run from the project folder:
  python make_figures.py

Reads  football/results_large/football_*.jsonl  and  models/lora_main/log_history.json
Writes figures/accuracy_overall.png, figures/accuracy_by_type.png, figures/training_curves.png
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("figures")
RES = Path("football/results_large")
LOG = Path("models/lora_main/log_history.json")
ORDER = ["base", "grpo", "ours"]
LABEL = {"base": "Base (Qwen2.5-3B-Instruct)", "grpo": "vishal's GRPO", "ours": "GG's GRPO"}
COLOR = {"base": "#9aa0a6", "grpo": "#c9a227", "ours": "#2a6fdb"}
TYPE_NAME = {"combine": "Combine stats", "compare_avg": "Compare to average", "rate_rank": "Rate then rank",
             "trend": "Trend over seasons", "filter_rank": "Filter then rank", "budget": "Budget (best pair)"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_runs():
    runs = {}
    for m in ORDER:
        f = RES / f"football_{m}.jsonl"
        if f.exists():
            runs[m] = pd.read_json(f, lines=True).drop_duplicates("id").set_index("id")
    if not runs:
        raise SystemExit(f"No results in {RES}/")
    return runs


def fig_overall(runs):
    fig, ax = plt.subplots(figsize=(7, 4))
    ms = [m for m in ORDER if m in runs]
    for i, m in enumerate(ms):
        df = runs[m]
        k, n = int(df["correct_lenient"].sum()), len(df)
        lo, hi = wilson(k, n)
        p = k / n
        ax.barh(i, p * 100, color=COLOR[m], height=0.6)
        ax.errorbar(p * 100, i, xerr=[[(p - lo) * 100], [(hi - p) * 100]], color="black", capsize=4, lw=1.2)
        ax.text(hi * 100 + 1.5, i, f"{p*100:.1f}%", va="center", fontweight="bold")
    ax.set_yticks(range(len(ms)), [LABEL[m] for m in ms])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy on 300 held-out football questions (%), with 95% CI")
    fig.suptitle("GG's GRPO is about 20 points above both other models", x=0.02, ha="left", fontsize=12)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_overall.png", dpi=200)
    plt.close(fig)


def fig_by_type(runs):
    ms = [m for m in ORDER if m in runs]
    acc = pd.DataFrame({m: runs[m].groupby("type")["correct_lenient"].mean() * 100 for m in ms})
    order = [t for t in TYPE_NAME if t in acc.index]
    if "ours" in acc:
        order = sorted(order, key=lambda t: -acc.loc[t, "ours"])
    acc = acc.loc[order]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.26
    for j, m in enumerate(ms):
        xs = [i + (j - (len(ms) - 1) / 2) * w for i in range(len(acc))]
        bars = ax.bar(xs, acc[m], width=w, color=COLOR[m], label=LABEL[m])
        for x, v in zip(xs, acc[m]):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(acc)), [TYPE_NAME[t] for t in acc.index], rotation=0, fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%), 50 questions per type")
    ax.set_title("GG's GRPO leads on five of six question types", loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_by_type.png", dpi=200)
    plt.close(fig)


def find_key(rows, *words):
    keys = {k for r in rows for k in r}
    for k in sorted(keys):
        if all(w in k for w in words) and k.endswith("mean"):
            return k
    for k in sorted(keys):
        if all(w in k for w in words):
            return k
    return None


def fig_training():
    if not LOG.exists():
        print(f"skip training curves: {LOG} not found")
        return
    rows = [r for r in json.loads(LOG.read_text()) if "step" in r]
    df = pd.DataFrame(rows)
    panels = [("Correctness reward (max 2.0)", find_key(rows, "correctness")),
              ("Format reward (max 0.5)", find_key(rows, "format")),
              ("Mean answer length (tokens)", find_key(rows, "mean_length") or find_key(rows, "completion_length"))]
    panels = [(t, k) for t, k in panels if k]
    if not panels:
        print("skip training curves: no reward keys found in log; keys are:", sorted(df.columns))
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    axes = [axes] if len(panels) == 1 else axes
    for ax, (title, k) in zip(axes, panels):
        s = df[["step", k]].dropna()
        ax.plot(s["step"], s[k], color="#2a6fdb", alpha=0.25, lw=1)
        ax.plot(s["step"], s[k].rolling(25, min_periods=1).mean(), color="#2a6fdb", lw=2)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Training step")
    fig.suptitle("GG's GRPO training, 510 steps on an A100 (light: per step, dark: 25-step average)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    runs = load_runs()
    fig_overall(runs)
    fig_by_type(runs)
    fig_training()
    print("Saved:", ", ".join(str(p) for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
