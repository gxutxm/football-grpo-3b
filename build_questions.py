"""
Stage 4: build the football test set from data/players_clean.csv.

Usage:
  python build_questions.py

Writes
  football/questions.jsonl   48 questions (6 types x 8), each with its table, question text,
                             reference answer, answer kind and the rows it was built from
  football/questions_preview.md   all 48 in readable form, for checking by hand

Rules every question must pass (otherwise it is redrawn):
  - 5 to 8 players, outfield only, each with at least 900 minutes in every season shown
  - needs at least two steps (no answer can be read from a single cell)
  - name answers have a clear winner: the best value beats the runner-up by at least 5%
  - fixed random seed, so the same file is produced every time
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261208
PER_TYPE = 8
MIN_MINUTES = 900
MARGIN = 1.05
OUT = Path("football")
rng = np.random.default_rng(SEED)

df = pd.read_csv("data/players_clean.csv")
df = df[~df["pos"].fillna("").str.contains("GK")]

# 2024-25 league season: one row per player and club
cur = df[(df["season"] == "2024-25") & (df["minutes"] >= MIN_MINUTES)].copy()
cur = cur.dropna(subset=["minutes", "goals", "assists", "xg", "prog_passes", "age"])
cur["age"] = cur["age"].astype(int)
# a player who changed clubs mid-season has two rows; keep his longer stint so no name
# appears twice in a table
cur = cur.sort_values("minutes", ascending=False).drop_duplicates("player").reset_index(drop=True)
cur["label"] = cur["player"] + " (" + cur["club"] + ")"

# old seasons (all competitions): one row per player per season, clubs summed
old = df[df["competitions"] == "all"].groupby(["season", "player", "nation"], as_index=False) \
        .agg(minutes=("minutes", "sum"), goals=("goals", "sum"), assists=("assists", "sum"))
OLD_PAIRS = [("2018-19", "2019-20"), ("2019-20", "2020-21"), ("2020-21", "2021-22"),
             ("2021-22", "2022-23"), ("2018-19", "2020-21"), ("2020-21", "2022-23")]


def md_table(rows, cols, headers):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in rows.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:g}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sample(pool, n=None):
    n = n or int(rng.integers(5, 9))
    return pool.iloc[rng.choice(len(pool), size=n, replace=False)].reset_index(drop=True)


def clear_winner(values):
    s = sorted(values, reverse=True)
    return s[0] > 0 and s[0] >= MARGIN * s[1]


# ------------------------------------------------------------------ question types

def q_rate_rank():
    t = sample(cur)
    per90 = t["prog_passes"] / t["minutes"] * 90
    win = int(per90.idxmax())
    if not clear_winner(per90) or win == int(t["prog_passes"].idxmax()):
        return None
    return dict(
        table=md_table(t, ["label", "minutes", "prog_passes"], ["Player", "Minutes", "Progressive passes"]),
        question="Which player has the most progressive passes per 90 minutes?",
        answer=t.loc[win, "player"], kind="name",
        steps="divide by minutes, multiply by 90, compare", rows=t["label"].tolist())


def q_filter_rank():
    t = sample(cur)
    young = t[t["age"] < 23]
    if len(young) < 2 or len(young) == len(t):
        return None
    win = young["xg"].idxmax()
    if not clear_winner(young["xg"]) or t["xg"].idxmax() == win:
        return None  # the overall leader must be 23 or older, so the filter matters
    return dict(
        table=md_table(t, ["label", "age", "minutes", "xg"], ["Player", "Age", "Minutes", "xG"]),
        question="Among the players younger than 23, who has the highest xG?",
        answer=t.loc[win, "player"], kind="name",
        steps="filter by age, compare xG", rows=t["label"].tolist())


def q_compare_avg():
    t = sample(cur)
    if t["assists"].nunique() < 3:
        return None
    ans = round(float(t["assists"].max() - t["assists"].mean()), 2)
    return dict(
        table=md_table(t, ["label", "minutes", "assists"], ["Player", "Minutes", "Assists"]),
        question=("How many more assists does the player with the most assists have than the "
                  "average number of assists of all players in the table? Round to 2 decimal places."),
        answer=ans, kind="number",
        steps="average, maximum, subtract", rows=t["label"].tolist())


def q_combine():
    t = sample(cur)
    ga = t["goals"] + t["assists"]
    per90 = ga / t["minutes"] * 90
    win = int(per90.idxmax())
    if not clear_winner(per90) or win == int(ga.idxmax()):
        return None
    return dict(
        table=md_table(t, ["label", "minutes", "goals", "assists"], ["Player", "Minutes", "Goals", "Assists"]),
        question="Which player has the most goals plus assists per 90 minutes?",
        answer=t.loc[win, "player"], kind="name",
        steps="add goals and assists, divide by minutes, multiply by 90, compare", rows=t["label"].tolist())


def q_budget():
    t = sample(cur)
    if t["goals"].nunique() < 4:
        return None  # avoid trivial tables where most players score the same
    mins, gls = t["minutes"].tolist(), t["goals"].tolist()
    top2 = sorted(range(len(t)), key=lambda i: gls[i], reverse=True)[:2]
    cap_lo = max(mins) + 1
    cap_hi = mins[top2[0]] + mins[top2[1]] - 1  # the two top scorers must not fit together
    if cap_hi <= cap_lo:
        return None
    cap = int(rng.integers(cap_lo, cap_hi) // 100 * 100)
    if cap < cap_lo:
        return None
    best = max((gls[i] + gls[j] for i in range(len(t)) for j in range(i + 1, len(t))
                if mins[i] + mins[j] <= cap), default=None)
    if best is None or best <= 0:
        return None
    return dict(
        table=md_table(t, ["label", "minutes", "goals"], ["Player", "Minutes", "Goals"]),
        question=(f"Pick exactly two players whose combined minutes are at most {cap}. "
                  "What is the largest total number of goals such a pair can have?"),
        answer=float(best), kind="number",
        steps="check pairs against the minutes limit, sum goals, take the maximum", rows=t["label"].tolist())


def q_trend():
    a, b = OLD_PAIRS[int(rng.integers(len(OLD_PAIRS)))]
    sa = old[(old["season"] == a) & (old["minutes"] >= MIN_MINUTES)]
    sb = old[(old["season"] == b) & (old["minutes"] >= MIN_MINUTES)]
    both = sa.merge(sb, on=["player", "nation"], suffixes=("_a", "_b"))
    both = both[(both["goals_a"] + both["goals_b"]) > 0]
    if len(both) < 8:
        return None
    t = sample(both)
    change = t["goals_b"] / t["minutes_b"] * 90 - t["goals_a"] / t["minutes_a"] * 90
    win = int(change.idxmax())
    if not clear_winner(change) or win == int((t["goals_b"] - t["goals_a"]).idxmax()):
        return None
    t["label"] = t["player"]
    return dict(
        table=md_table(t, ["label", "minutes_a", "goals_a", "minutes_b", "goals_b"],
                       ["Player", f"Minutes {a}", f"Goals {a}", f"Minutes {b}", f"Goals {b}"]),
        question=(f"Which player had the largest increase in goals per 90 minutes from {a} to {b}? "
                  "(Stats are for all competitions.)"),
        answer=t.loc[win, "player"], kind="name",
        steps="goals per 90 in each season, subtract, compare", rows=t["label"].tolist())


# Added after the pilot: models confused the answer type (names for number questions).
ANSWER_FORMAT = {"name": " Answer with the player's name only.", "number": " Answer with a number only."}

TYPES = {"rate_rank": q_rate_rank, "filter_rank": q_filter_rank, "compare_avg": q_compare_avg,
         "combine": q_combine, "budget": q_budget, "trend": q_trend}


def main():
    OUT.mkdir(exist_ok=True)
    qs, preview = [], ["# Football test set (seed %d)\n" % SEED]
    for qtype, fn in TYPES.items():
        made, tries = 0, 0
        while made < PER_TYPE:
            tries += 1
            if tries > 5000:
                raise SystemExit(f"Could not build {PER_TYPE} valid '{qtype}' questions")
            q = fn()
            if q is None or any(q["table"] == x["table"] for x in qs):
                continue
            made += 1
            q = {"id": f"{qtype}_{made}", "type": qtype, **q}
            q["question"] += ANSWER_FORMAT[q["kind"]]
            q["prompt"] = f"{q['table']}\n\n{q['question']}"
            qs.append(q)
            preview.append(f"## {q['id']}\n\n{q['prompt']}\n\n**Reference:** {q['answer']}  "
                           f"({q['kind']}; steps: {q['steps']})\n")
        print(f"{qtype:<12} {PER_TYPE} questions ({tries} draws)")

    with open(OUT / "questions.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps(q, default=float) + "\n")
    (OUT / "questions_preview.md").write_text("\n".join(preview))
    print(f"\nWrote {len(qs)} questions to {OUT}/questions.jsonl and {OUT}/questions_preview.md")


if __name__ == "__main__":
    main()
