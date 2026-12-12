"""
Build a LARGE held-out football test set: 300 questions (6 types x 50).

Usage:
  python build_test_large.py      # after build_questions.py and build_train_questions.py

Why: 48 questions can only prove large differences. 300 can prove gaps of roughly 8-10 points.

Rules (the script stops if any fails)
  - only players that appear in NO training table (the same held-out pool as the 48)
  - no table identical to any of the 48 test tables or any training table
  - same generator, rules and answer-format wording as the 48; a new seed
Writes football/questions_large.jsonl and football/questions_large_preview.md
"""

import hashlib
import json
from pathlib import Path

import numpy as np

import build_questions as bq

SEED = 99_000_123
PER_TYPE = 50
TEST48 = Path("football/questions.jsonl")
TRAIN = Path("football/train_questions.jsonl")
OUT = Path("football/questions_large.jsonl")


def names_in(q):
    return {r.split(" (")[0] for r in q["rows"]}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    test48 = [json.loads(l) for l in open(TEST48)]
    train = [json.loads(l) for l in open(TRAIN)]
    h48, htr = sha(TEST48), sha(TRAIN)
    train_players = set().union(*(names_in(q) for q in train))
    old_tables = {q["table"] for q in test48 + train}

    n_cur, n_old = len(bq.cur), len(bq.old)
    bq.cur = bq.cur[~bq.cur["player"].isin(train_players)].reset_index(drop=True)
    bq.old = bq.old[~bq.old["player"].isin(train_players)].reset_index(drop=True)
    print(f"Players seen in training: {len(train_players)} (all excluded)")
    print(f"2024-25 pool: {n_cur} -> {len(bq.cur)} players; old-season rows: {n_old} -> {len(bq.old)}")
    bq.rng = np.random.default_rng(SEED)

    qs, seen = [], set(old_tables)
    for qtype, fn in bq.TYPES.items():
        made, tries = 0, 0
        while made < PER_TYPE:
            tries += 1
            if tries > 300_000:
                raise SystemExit(f"Could not build {PER_TYPE} '{qtype}' questions from the held-out pool")
            q = fn()
            if q is None or q["table"] in seen:
                continue
            seen.add(q["table"])
            made += 1
            q = {"id": f"L_{qtype}_{made}", "type": qtype, **q}
            q["question"] += bq.ANSWER_FORMAT[q["kind"]]
            q["prompt"] = f"{q['table']}\n\n{q['question']}"
            qs.append(q)
        print(f"{qtype:<12} {PER_TYPE} questions ({tries} draws)")

    leaked = set().union(*(names_in(q) for q in qs)) & train_players
    assert not leaked, f"training players leaked into the large test: {sorted(leaked)[:10]}"
    assert not any(q["table"] in old_tables for q in qs), "a table repeats an earlier one"
    assert sha(TEST48) == h48 and sha(TRAIN) == htr, "an existing question file changed"

    with open(OUT, "w") as f:
        for q in qs:
            f.write(json.dumps(q, default=float) + "\n")
    Path("football/questions_large_preview.md").write_text("\n".join(
        f"## {q['id']}\n\n{q['prompt']}\n\n**Reference:** {q['answer']}\n" for q in qs))
    print(f"\nWrote {len(qs)} questions to {OUT}")
    print("Checks: 0 training players, 0 repeated tables, existing question files unchanged")


if __name__ == "__main__":
    main()
