"""
Independent check of football/questions.jsonl.

Usage:
  python verify_questions.py                                   # the 48 test questions
  python verify_questions.py football/train_questions.jsonl    # the training questions

Recomputes every reference answer from the markdown table in the prompt (exactly what the
models see), not from the dataset, and checks the test-set rules. Any mismatch is printed;
the last line says PASS or FAIL.
"""

import json
import re
import sys

import pandas as pd


def parse_table(prompt):
    lines = [l for l in prompt.splitlines() if l.startswith("|")]
    head = [h.strip() for h in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines[2:]]
    t = pd.DataFrame(rows, columns=head)
    for c in head[1:]:
        t[c] = pd.to_numeric(t[c])
    t["name"] = t["Player"].str.replace(r"\s*\(.*\)$", "", regex=True)
    return t


def second_best_ratio(s):
    v = sorted(s, reverse=True)
    return v[0] / v[1] if v[1] > 0 else float("inf")


def recompute(q):
    t = parse_table(q["prompt"])
    k = q["type"]
    if k == "rate_rank":
        v = t["Progressive passes"] / t["Minutes"] * 90
        return t.loc[v.idxmax(), "name"], second_best_ratio(v), t.loc[t["Progressive passes"].idxmax(), "name"]
    if k == "filter_rank":
        y = t[t["Age"] < 23]
        return t.loc[y["xG"].idxmax(), "name"], second_best_ratio(y["xG"]), t.loc[t["xG"].idxmax(), "name"]
    if k == "compare_avg":
        return round(t["Assists"].max() - t["Assists"].mean(), 2), None, None
    if k == "combine":
        ga = t["Goals"] + t["Assists"]
        v = ga / t["Minutes"] * 90
        return t.loc[v.idxmax(), "name"], second_best_ratio(v), t.loc[ga.idxmax(), "name"]
    if k == "budget":
        cap = int(re.search(r"at most (\d+)", q["question"]).group(1))
        m, g = t["Minutes"].tolist(), t["Goals"].tolist()
        return float(max(g[i] + g[j] for i in range(len(t)) for j in range(i + 1, len(t))
                         if m[i] + m[j] <= cap)), None, None
    if k == "trend":
        mc = [c for c in t.columns if c.startswith("Minutes")]
        gc = [c for c in t.columns if c.startswith("Goals")]
        v = t[gc[1]] / t[mc[1]] * 90 - t[gc[0]] / t[mc[0]] * 90
        raw = t[gc[1]] - t[gc[0]]
        return t.loc[v.idxmax(), "name"], second_best_ratio(v), t.loc[raw.idxmax(), "name"]
    raise ValueError(k)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "football/questions.jsonl"
    qs = [json.loads(l) for l in open(path)]
    problems = []
    for q in qs:
        t = parse_table(q["prompt"])
        ans, ratio, single_cell = recompute(q)
        if not 5 <= len(t) <= 8:
            problems.append(f"{q['id']}: {len(t)} rows")
        if not t["name"].is_unique:
            problems.append(f"{q['id']}: a player name appears twice")
        if q["kind"] == "name":
            if ans != q["answer"]:
                problems.append(f"{q['id']}: reference {q['answer']!r} but table gives {ans!r}")
            if ratio < 1.05:
                problems.append(f"{q['id']}: winner margin only {ratio:.3f}")
            if single_cell == ans:
                problems.append(f"{q['id']}: answer readable from the largest raw value")
        else:
            if abs(ans - q["answer"]) > 1e-9:
                problems.append(f"{q['id']}: reference {q['answer']} but table gives {ans}")
    by_type = pd.Series([q["type"] for q in qs]).value_counts()
    print(f"{len(qs)} questions; per type: {by_type.to_dict()}")
    for p in problems:
        print("PROBLEM:", p)
    print("PASS" if not problems else f"FAIL ({len(problems)} problems)")


if __name__ == "__main__":
    main()
