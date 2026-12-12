"""
Stage 2 analysis: metrics, paired comparison and integrity checks for the GSM8K run.

Usage:
  python analyze.py

Reads   results/gsm8k_base.jsonl, results/gsm8k_grpo.jsonl
Writes  results/gsm8k_summary.csv      one row per model, all metrics
        results/gsm8k_paired.csv       one row per question, both models side by side
        results/handcheck_sample.csv   20 random answers per model to grade by hand
        results/speed_by_session.csv   tokens/second per run session (battery vs charger check)
"""

import json
import math
from pathlib import Path

import pandas as pd

RES = Path("results")
MODELS = ["base", "grpo"]
N_EXPECTED = 1319
SESSION_GAP_MIN = 10  # a gap longer than this between answers starts a new session


def load(name):
    rows = [json.loads(l) for l in open(RES / f"gsm8k_{name}.jsonl") if l.strip()]
    df = pd.DataFrame(rows)
    df["time_utc"] = pd.to_datetime(df["time_utc"])
    return df


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on discordant counts b and c."""
    b, c = int(b), int(c)  # plain ints: numpy ints overflow in 2 ** n
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def integrity(name, df):
    problems = []
    if df["gsm8k_index"].duplicated().any():
        dups = df.loc[df["gsm8k_index"].duplicated(), "gsm8k_index"].tolist()
        problems.append(f"duplicate indices {dups[:10]} (keeping the first answer)")
    missing = sorted(set(range(N_EXPECTED)) - set(df["gsm8k_index"]))
    if missing:
        problems.append(f"{len(missing)} missing indices, e.g. {missing[:10]}")
    commits = df["model_commit"].dropna().unique()
    if len(commits) > 1:
        problems.append(f"more than one model commit: {list(commits)}")
    print(f"[{name}] rows={len(df)} unique={df['gsm8k_index'].nunique()} "
          f"commit={commits[0] if len(commits) else None}")
    for p in problems:
        print(f"[{name}] WARNING: {p}")
    return df.drop_duplicates("gsm8k_index", keep="first").sort_values("gsm8k_index")


def summarize(name, df):
    n = len(df)
    kl, ks = int(df["correct_lenient"].sum()), int(df["correct_strict"].sum())
    lo_l, hi_l = wilson(kl, n)
    lo_s, hi_s = wilson(ks, n)
    m = df["extraction_method"].value_counts()
    return {
        "model": name,
        "n": n,
        "acc_lenient": kl / n, "acc_lenient_ci_low": lo_l, "acc_lenient_ci_high": hi_l,
        "acc_strict": ks / n, "acc_strict_ci_low": lo_s, "acc_strict_ci_high": hi_s,
        "pct_final_answer_line": m.get("final_answer_line", 0) / n,
        "pct_boxed": m.get("boxed", 0) / n,
        "pct_last_number": m.get("last_number", 0) / n,
        "pct_unparseable": m.get("unparseable", 0) / n,
        "pct_hit_token_limit": df["hit_token_limit"].mean(),
        "gen_seconds_mean": df["gen_seconds"].mean(),
        "gen_seconds_median": df["gen_seconds"].median(),
        "new_tokens_mean": df["new_tokens"].mean(),
        "new_tokens_median": df["new_tokens"].median(),
        "tokens_per_second_median": df["tokens_per_second"].median(),
    }


def sessions(name, df):
    d = df.sort_values("time_utc").copy()
    gap = d["time_utc"].diff().dt.total_seconds().div(60).fillna(0)
    d["session"] = (gap > SESSION_GAP_MIN).cumsum() + 1
    out = d.groupby("session").agg(
        first_q=("gsm8k_index", "min"), last_q=("gsm8k_index", "max"),
        n=("gsm8k_index", "size"),
        start_utc=("time_utc", "min"), end_utc=("time_utc", "max"),
        tps_median=("tokens_per_second", "median"),
        tps_p10=("tokens_per_second", lambda s: s.quantile(0.1)),
    ).reset_index()
    out.insert(0, "model", name)
    return out


def main():
    dfs = {m: integrity(m, load(m)) for m in MODELS}

    # ---- per-model summary
    summary = pd.DataFrame([summarize(m, dfs[m]) for m in MODELS])
    summary.to_csv(RES / "gsm8k_summary.csv", index=False)

    # ---- paired comparison
    cols = ["gsm8k_index", "correct_lenient", "correct_strict", "predicted_answer",
            "extraction_method", "new_tokens", "gen_seconds", "hit_token_limit"]
    p = dfs["base"][cols + ["question", "reference_answer"]].merge(
        dfs["grpo"][cols], on="gsm8k_index", suffixes=("_base", "_grpo"))
    def bucket(r):
        b, g = r["correct_lenient_base"], r["correct_lenient_grpo"]
        return "both_right" if b and g else "only_base" if b else "only_grpo" if g else "both_wrong"
    p["bucket"] = p.apply(bucket, axis=1)
    p.to_csv(RES / "gsm8k_paired.csv", index=False)

    counts = p["bucket"].value_counts()
    b, c = int(counts.get("only_base", 0)), int(counts.get("only_grpo", 0))
    p_len = mcnemar_exact(b, c)
    bs = int((p["correct_strict_base"] & ~p["correct_strict_grpo"]).sum())
    cs = int((~p["correct_strict_base"] & p["correct_strict_grpo"]).sum())
    p_str = mcnemar_exact(bs, cs)

    # ---- hand-check sample
    samples = []
    for m in MODELS:
        s = dfs[m].sample(20, random_state=42)[
            ["gsm8k_index", "reference_answer", "predicted_answer", "extraction_method",
             "correct_lenient", "response"]].copy()
        s["response_end"] = s.pop("response").str[-300:]
        s.insert(0, "model", m)
        s["human_says_correct"] = ""
        samples.append(s)
    pd.concat(samples).to_csv(RES / "handcheck_sample.csv", index=False)

    # ---- speed by session
    sp = pd.concat([sessions(m, dfs[m]) for m in MODELS])
    sp.to_csv(RES / "speed_by_session.csv", index=False)

    # ---- truncated questions (for the 1,024-token sensitivity rerun)
    trunc = sorted(set(p.loc[p["hit_token_limit_base"] | p["hit_token_limit_grpo"], "gsm8k_index"]))
    (RES / "truncated_indices.json").write_text(json.dumps(trunc))

    # ---- report
    pd.set_option("display.width", 140)
    print("\n================ GSM8K RESULTS ================")
    for _, r in summary.iterrows():
        print(f"\n{r['model'].upper()}  (n={r['n']})")
        print(f"  Accuracy, lenient : {r['acc_lenient']:.1%}  "
              f"(95% CI {r['acc_lenient_ci_low']:.1%}-{r['acc_lenient_ci_high']:.1%})")
        print(f"  Accuracy, strict  : {r['acc_strict']:.1%}  "
              f"(95% CI {r['acc_strict_ci_low']:.1%}-{r['acc_strict_ci_high']:.1%})")
        print(f"  Answer format     : final line {r['pct_final_answer_line']:.1%}, "
              f"boxed {r['pct_boxed']:.1%}, last number {r['pct_last_number']:.1%}, "
              f"unparseable {r['pct_unparseable']:.1%}")
        print(f"  Hit token limit   : {r['pct_hit_token_limit']:.1%}")
        print(f"  Response time     : median {r['gen_seconds_median']:.2f}s, mean {r['gen_seconds_mean']:.2f}s")
        print(f"  Answer length     : median {r['new_tokens_median']:.0f} tokens, mean {r['new_tokens_mean']:.1f}")
        print(f"  Speed             : median {r['tokens_per_second_median']:.1f} tokens/s")
    print("\nPAIRED (lenient)")
    for k in ["both_right", "only_base", "only_grpo", "both_wrong"]:
        print(f"  {k:<11} {counts.get(k, 0)}")
    print(f"  McNemar exact p = {p_len:.4g}  (discordant: base-only {b}, grpo-only {c})")
    print(f"PAIRED (strict): base-only {bs}, grpo-only {cs}, McNemar exact p = {p_str:.4g}")
    print("\nSPEED BY SESSION (check battery vs charger)")
    print(sp[["model", "session", "first_q", "last_q", "n", "start_utc", "tps_median", "tps_p10"]]
          .to_string(index=False))
    print(f"\nQuestions where either model hit the token limit: {len(trunc)} -> results/truncated_indices.json")
    print("Files written: gsm8k_summary.csv, gsm8k_paired.csv, handcheck_sample.csv, speed_by_session.csv")


if __name__ == "__main__":
    main()
