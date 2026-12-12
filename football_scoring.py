"""
Shared answer checker for the football questions.

Used by BOTH run_football.py (evaluation) and the GRPO reward functions (training), so the
model is rewarded by exactly the rule it is later graded by. No torch import: runs anywhere.

A question is a dict with: answer (name or number), kind ("name" or "number"), rows (table
row labels like "Bukayo Saka (Arsenal)").
"""

import re
import unicodedata

SYSTEM_PROMPT = (
    "You are a careful football data analyst. Use only the numbers in the table. "
    "Solve the problem step by step. On the last line, write exactly: "
    "Final answer: <player name or number>"
)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def table_names(q):
    return [re.sub(r"\s*\(.*\)$", "", r) for r in q["rows"]]


def final_text(response):
    """(text, method): text after the last 'Final answer:', else \\boxed{}, else the last line."""
    m = re.findall(r"Final answer:\s*(.+)", response, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("*").strip(), "final_answer_line"
    m = re.findall(r"\\boxed\{([^}]*)\}", response)
    if m:
        return m[-1].strip(), "boxed"
    lines = [l for l in response.strip().splitlines() if l.strip()]
    return (lines[-1] if lines else ""), "last_line"


def name_correct(text, q):
    """Correct if the reference name is in the answer text and no other player's name is."""
    t, ref = norm(text), norm(q["answer"])
    if not ref or ref not in t:
        return False
    others = [norm(n) for n in table_names(q) if norm(n) != ref and norm(n) not in ref]
    return not any(o in t for o in others)


def number_correct(text, ref):
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return False, None
    pred = float(nums[0].replace(",", ""))
    return abs(pred - ref) <= max(0.01, 0.005 * abs(ref)), pred


def score(response, q):
    text, method = final_text(response)
    if q["kind"] == "name":
        ok, pred = name_correct(text, q), text
    else:
        ok, pred = number_correct(text, float(q["answer"]))
    lenient = bool(ok)
    return {
        "answer_text": text[:200],
        "predicted": pred,
        "extraction_method": method,
        "correct_lenient": lenient,
        "correct_strict": lenient and method == "final_answer_line",
    }
