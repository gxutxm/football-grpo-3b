"""
Automatic error analysis of the wrong football answers (300-question held-out test).

Every wrong answer gets one cause, checked against the question's own table:
  Ran out of tokens              the answer hit the 1,024-token limit before "Final answer:"
  Not a player in the table      the answer names nobody in the table ("None", a partial name)
  Ignored the age filter         filter_rank: the chosen player is too old to qualify
  Skipped the per-90 step        the chosen player leads on raw totals, not on the per-90 rate
  Arithmetic error               the model's own per-player numbers are wrong (more than 3% off)
  Comparison error               its numbers are right, but it picked the wrong player from them
  Answered minutes, not goals    budget: a number above 100 (a minutes total)
  Broke the minutes limit        budget: answer too high; only reachable by a pair over the cap
  Missed the best pair           budget: answer too low
  Wrong pair / wrong sum         budget: any other wrong number
  Arithmetic error (average)     compare_avg: wrong max-minus-average

Usage:  python error_analysis.py   ->  football/results_large/error_causes.csv and a printed summary
"""

import json
import re
import unicodedata
from itertools import combinations
from pathlib import Path

import pandas as pd

D = Path("football/results_large")
Q = Path("football/questions_large.jsonl")
LABEL = {"base": "Base", "grpo": "vishal's GRPO", "ours": "GG's GRPO"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", s).strip()


def parse_table(md):
    lines = [l for l in md.strip().splitlines() if l.startswith("|")]
    head = [h.strip() for h in lines[0].strip("|").split("|")]
    rows = []
    for l in lines[2:]:
        cells = [c.strip() for c in l.strip("|").split("|")]
        r = dict(zip(head, cells))
        r["name"] = re.sub(r"\s*\(.*\)$", "", r[head[0]]).strip()
        for k in head[1:]:
            r[k] = float(r[k])
        rows.append(r)
    return head, rows


def find_player(pred, rows):
    p = norm(pred)
    hits = [r for r in rows if norm(r["name"]) and (norm(r["name"]) == p or norm(r["name"]) in p)]
    return hits[0] if len(hits) == 1 else None


def true_values(q, head, rows):
    """The quantity the question ranks on, per player, and the raw-total version of it."""
    t = q["type"]
    if t == "rate_rank":
        stat = [h for h in head if h not in ("Player", "Minutes", "Age")][0]
        return {r["name"]: r[stat] / r["Minutes"] * 90 for r in rows}, {r["name"]: r[stat] for r in rows}
    if t == "combine":
        return ({r["name"]: (r["Goals"] + r["Assists"]) / r["Minutes"] * 90 for r in rows},
                {r["name"]: r["Goals"] + r["Assists"] for r in rows})
    if t == "trend":
        m = sorted([h for h in head if h.startswith("Minutes")])
        g = sorted([h for h in head if h.startswith("Goals")])
        return ({r["name"]: r[g[1]] / r[m[1]] * 90 - r[g[0]] / r[m[0]] * 90 for r in rows},
                {r["name"]: r[g[1]] - r[g[0]] for r in rows})
    return None, None


def model_values(response, rows):
    """Last number the model wrote on a line that names each player (its own per-player result)."""
    out = {}
    for line in response.splitlines():
        for r in rows:
            if norm(r["name"]) and norm(r["name"]) in norm(line):
                clean = re.sub(r"(per\s*)?90\s*min\w*|per\s*90", "", line.replace(",", ""), flags=re.I)
                nums = re.findall(r"-?\d+(?:\.\d+)?", clean)
                if nums:
                    out[r["name"]] = float(nums[-1])
    return out


def cause(q, rec):
    if rec["hit_token_limit"]:
        return "Ran out of tokens"
    head, rows = parse_table(q["table"])
    t = q["type"]
    if q["kind"] == "number":
        try:
            pred = float(str(rec["predicted"]).replace(",", ""))
        except (TypeError, ValueError):
            return "Not a number"
        if t == "compare_avg":
            return "Arithmetic error (average)"
        cap = float(re.search(r"at most (\d+)", q["question"]).group(1))
        if pred > 100:
            return "Answered minutes, not goals"
        if pred > q["answer"]:
            over = {a["Goals"] + b["Goals"] for a, b in combinations(rows, 2) if a["Minutes"] + b["Minutes"] > cap}
            return "Broke the minutes limit" if pred in over else "Wrong pair / wrong sum"
        if pred < q["answer"]:
            ok = {a["Goals"] + b["Goals"] for a, b in combinations(rows, 2) if a["Minutes"] + b["Minutes"] <= cap}
            return "Missed the best pair" if pred in ok else "Wrong pair / wrong sum"
        return "Wrong pair / wrong sum"
    player = find_player(rec["predicted"], rows)
    if player is None:
        return "Not a player in the table"
    if t == "filter_rank":
        limit = float(re.search(r"younger than (\d+)", q["question"]).group(1))
        if player["Age"] >= limit:
            return "Ignored the age filter"
        if norm(q["answer"]) not in norm(rec["response"]):
            return "Left out an eligible player"
        return "Comparison error"
    true, raw = true_values(q, head, rows)
    if true is None:
        return "Other"
    best = max(true, key=true.get)
    mv = model_values(rec["response"], rows)
    close = lambda v, ref: abs(v - ref) <= max(0.03 * abs(ref), 0.02)
    if best in mv and max(mv, key=mv.get) == best:
        return "Comparison error"          # its own numbers point to the right player
    ok_true = sum(close(v, true[n]) for n, v in mv.items() if n in true)
    ok_raw = sum(close(v, raw[n]) for n, v in mv.items() if n in raw)
    if max(raw, key=raw.get) == player["name"] and (not mv or ok_raw > ok_true):
        return "Skipped the per-90 step"
    if mv and ok_true == len(mv):
        return "Comparison error"
    return "Arithmetic error"


def main():
    qs = {q["id"]: q for q in map(json.loads, open(Q))}
    rows = []
    for m in LABEL:
        f = D / f"football_{m}.jsonl"
        if not f.exists():
            continue
        df = pd.read_json(f, lines=True).drop_duplicates("id")
        for rec in df.to_dict("records"):
            if rec["correct_lenient"]:
                continue
            q = qs[rec["id"]]
            rows.append({"model": m, "id": rec["id"], "type": q["type"], "reference": q["answer"],
                         "predicted": str(rec["predicted"])[:60], "cause": cause(q, rec)})
    out = pd.DataFrame(rows)
    out.to_csv(D / "error_causes.csv", index=False)
    tab = pd.crosstab(out["cause"], out["model"].map(LABEL))
    tab = tab[[LABEL[m] for m in LABEL if LABEL[m] in tab]]
    print("Wrong answers by cause (300 questions each)\n")
    print(tab.sort_values(tab.columns[-1], ascending=False).to_string())
    print("\nGG's GRPO, cause by question type\n")
    o = out[out["model"] == "ours"]
    print(pd.crosstab(o["cause"], o["type"]).to_string())


if __name__ == "__main__":
    main()
