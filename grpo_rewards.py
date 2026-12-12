"""
GRPO reward functions for the football questions (TRL / Unsloth GRPOTrainer format).

Each function receives the prompts, the sampled completions, and the dataset columns
(answer, kind, rows) as lists, and returns one float per completion. TRL logs each
function's mean separately, so the training curves show correctness and format apart.

  correctness_reward  2.0 if the answer is right, else 0.0
                      (same checker as the evaluation: football_scoring.score)
  format_reward       0.5 if the response ends with exactly one "Final answer: ..." line

Maximum total reward per completion: 2.5.
"""

import re

from football_scoring import score

FINAL_LINE = re.compile(r"Final answer:", re.IGNORECASE)


def _text(completion):
    # conversational format: [{"role": "assistant", "content": "..."}]; plain format: "..."
    if isinstance(completion, list):
        return completion[0]["content"] if completion else ""
    return str(completion)


def correctness_reward(prompts, completions, answer, kind, rows, **kwargs):
    out = []
    for c, a, k, r in zip(completions, answer, kind, rows):
        q = {"answer": a, "kind": k, "rows": r}
        out.append(2.0 if score(_text(c), q)["correct_lenient"] else 0.0)
    return out


def format_reward(prompts, completions, **kwargs):
    out = []
    for c in completions:
        t = _text(c).strip()
        lines = [l for l in t.splitlines() if l.strip()]
        ok = (len(FINAL_LINE.findall(t)) == 1 and bool(lines)
              and FINAL_LINE.search(lines[-1]) is not None)
        out.append(0.5 if ok else 0.0)
    return out


REWARD_FUNCS = [correctness_reward, format_reward]
