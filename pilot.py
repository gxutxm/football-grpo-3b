"""
Pilot: run a few GSM8K test questions through both models and save full outputs.

Models:
  base = Qwen/Qwen2.5-3B-Instruct
  grpo = vishal042002/Qwen2.5-3B-GRPO

Both run with transformers + PyTorch on Apple Silicon (MPS), with the same prompt,
greedy decoding and the same token limit. The models are loaded one at a time
to keep memory low.

Usage:
  python pilot.py                          # five-question pilot: questions 0-4
  python pilot.py --indices 0          # a single question
  python pilot.py --indices 10 11 12   # any list
Each model is loaded once and answers every question before the next model loads.
"""

import argparse
import gc
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "base": "Qwen/Qwen2.5-3B-Instruct",
    "grpo": "vishal042002/Qwen2.5-3B-GRPO",
}

# Fixed comparison rules. Change these only BEFORE the main run, never between models.
SYSTEM_PROMPT = (
    "You are a careful math assistant. Solve the problem step by step. "
    "On the last line, write exactly: Final answer: <number>"
)
GEN_SETTINGS = {"do_sample": False, "max_new_tokens": 512}

NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def to_number(s):
    """Turn '1,234', '$18' or '18.0' into a float. Returns None if it can't."""
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_answer(text):
    """Return (number, method). method is 'final_answer_line', 'last_number' or 'unparseable'."""
    m = re.findall(r"Final answer:\s*(" + NUM + ")", text, flags=re.IGNORECASE)
    if m:
        return to_number(m[-1]), "final_answer_line"
    nums = re.findall(NUM, text)
    if nums:
        return to_number(nums[-1]), "last_number"
    return None, "unparseable"


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def generate_one(model, tok, question, device):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    # return_dict=True gives the same output on old and new transformers versions
    enc = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            input_ids,
            attention_mask=attention_mask,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            temperature=None,
            top_p=None,
            top_k=None,
            **GEN_SETTINGS,
        )
    sync(device)
    gen_s = time.perf_counter() - t0

    new_tokens = out[0, input_ids.shape[1]:]
    response = tok.decode(new_tokens, skip_special_tokens=True)
    n_new = int(new_tokens.shape[0])
    return {
        "gen_seconds": round(gen_s, 2),
        "new_tokens": n_new,
        "tokens_per_second": round(n_new / gen_s, 2) if gen_s > 0 else None,
        "hit_token_limit": n_new >= GEN_SETTINGS["max_new_tokens"],
        "response_chars": len(response),
        "response": response,
    }


def load_model(name, repo, device):
    print(f"\n=== Loading {name}: {repo} ===")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16).to(device)
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"Loaded in {load_s:.1f}s")
    return model, tok, load_s


def free_model(model, device):
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="GSM8K test indices (0-1318); default is the five-question pilot")
    ap.add_argument("--out", default="results/pilot.jsonl")
    args = ap.parse_args()

    device = pick_device()
    print(f"Device: {device} | torch {torch.__version__}")

    ds = load_dataset("openai/gsm8k", "main", split="test")
    print(f"GSM8K test size: {len(ds)}")  # should be 1319

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    run_time = datetime.now(timezone.utc).isoformat()
    summary = []

    for name, repo in MODELS.items():
        model, tok, load_s = load_model(name, repo, device)
        commit = getattr(model.config, "_commit_hash", None)
        for idx in args.indices:
            row = ds[idx]
            question = row["question"]
            ref_text = row["answer"].split("####")[-1].strip()
            ref_num = to_number(ref_text)

            r = generate_one(model, tok, question, device)
            pred, method = extract_answer(r["response"])
            correct = pred is not None and ref_num is not None and abs(pred - ref_num) < 1e-6
            r = {
                "run_time_utc": run_time,
                "model_name": name,
                "model_repo": repo,
                "model_commit": commit,
                "device": device,
                "load_seconds": round(load_s, 2),
                "gsm8k_index": idx,
                "question": question,
                "reference_answer": ref_text,
                "reference_full_solution": row["answer"],
                "predicted_answer": pred,
                "extraction_method": method,
                "correct": correct,
                "system_prompt": SYSTEM_PROMPT,
                "gen_settings": GEN_SETTINGS,
                **r,
            }
            with open(args.out, "a") as f:
                f.write(json.dumps(r) + "\n")

            print(f"\n--- {name} | Q{idx} | reference {ref_text} "
                  f"| {r['new_tokens']} tokens, {r['gen_seconds']}s ---")
            print(r["response"])
            print(f"--- extracted: {pred} via {method} | correct: {correct} "
                  f"| hit token limit: {r['hit_token_limit']} ---")
            summary.append((name, idx, ref_text, pred, method, correct,
                            r["new_tokens"], r["gen_seconds"], r["tokens_per_second"],
                            r["hit_token_limit"]))
        free_model(model, device)

    print("\n================ PILOT SUMMARY ================")
    print(f"{'model':<5} {'Q':>4} {'ref':>8} {'pred':>10} {'method':<18} {'ok':<5} "
          f"{'tok':>4} {'sec':>6} {'tok/s':>6} {'limit':<5}")
    for (m, i, ref, pred, meth, ok, nt, sec, tps, lim) in summary:
        print(f"{m:<5} {i:>4} {ref:>8} {str(pred):>10} {meth:<18} {str(ok):<5} "
              f"{nt:>4} {sec:>6} {str(tps):>6} {str(lim):<5}")
    print(f"\nSaved {len(summary)} rows to {args.out}")


if __name__ == "__main__":
    main()