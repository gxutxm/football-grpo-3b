"""
Build the GRPO training questions, kept apart from the 48-question test set.

Usage:
  python build_train_questions.py          # after build_questions.py

Writes
  football/train_questions.jsonl   ~1,000 questions (6 types), same generator and rules as the
                                   test set, different seed
Guarantees (checked at the end, the script stops if any fails)
  - no player who appears in any of the 48 test tables appears in any training table
  - no training table is identical to a test table
  - the test file is not modified
"""

import hashlib
import json
from pathlib import Path

import numpy as np

import build_questions as bq

TRAIN_SEED = 7_000_001
PER_TYPE = 170  # 6 types x 170 = 1,020 questions
TEST = Path("football/questions.jsonl")
OUT = Path("football/train_questions.jsonl")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def names_in(q):
    return {r.split(" (")[0] for r in q["rows"]}


def main():
    test = [json.loads(l) for l in open(TEST)]
    test_hash = sha(TEST)
    test_players = set().union(*(names_in(q) for q in test))
    test_tables = {q["table"] for q in test}
    print(f"Test set: {len(test)} questions, {len(test_players)} distinct players (all excluded)")

    # remove every test player from both pools the generator draws from
    n_cur, n_old = len(bq.cur), len(bq.old)
    bq.cur = bq.cur[~bq.cur["player"].isin(test_players)].reset_index(drop=True)
    bq.old = bq.old[~bq.old["player"].isin(test_players)].reset_index(drop=True)
    print(f"2024-25 pool: {n_cur} -> {len(bq.cur)} players; old-season rows: {n_old} -> {len(bq.old)}")
    bq.rng = np.random.default_rng(TRAIN_SEED)

    qs = []
    seen_tables = set()
    for qtype, fn in bq.TYPES.items():
        made, tries = 0, 0
        while made < PER_TYPE:
            tries += 1
            if tries > 200_000:
                raise SystemExit(f"Could not build {PER_TYPE} '{qtype}' training questions")
            q = fn()
            if q is None or q["table"] in seen_tables:
                continue
            seen_tables.add(q["table"])
            made += 1
            q = {"id": f"train_{qtype}_{made}", "type": qtype, **q}
            q["question"] += bq.ANSWER_FORMAT[q["kind"]]
            q["prompt"] = f"{q['table']}\n\n{q['question']}"
            qs.append(q)
        print(f"{qtype:<12} {PER_TYPE} questions ({tries} draws)")

    # ---- guarantees
    leaked = set().union(*(names_in(q) for q in qs)) & test_players
    same_table = [q["id"] for q in qs if q["table"] in test_tables]
    assert not leaked, f"test players leaked into training: {sorted(leaked)[:10]}"
    assert not same_table, f"training tables identical to test tables: {same_table[:5]}"
    assert sha(TEST) == test_hash, "test file changed"

    with open(OUT, "w") as f:
        for q in qs:
            f.write(json.dumps(q, default=float) + "\n")
    print(f"\nWrote {len(qs)} questions to {OUT}")
    print("Checks: 0 test players in training tables, 0 identical tables, test file unchanged")


if __name__ == "__main__":
    main()
