"""
Shared code for the project: models, prompt, generation and answer extraction.

pilot.py, run_eval.py, the football extension and the Streamlit app all import
from here, so every part of the project uses exactly the same rules.
"""

import gc
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "base": "Qwen/Qwen2.5-3B-Instruct",
    "grpo": "vishal042002/Qwen2.5-3B-GRPO",
    "ours": "Qwen/Qwen2.5-3B-Instruct",  # + our GRPO LoRA adapter from Colab (see ADAPTERS)
}
# Models built by adding a LoRA adapter to a base model. The adapter is merged into the
# 16-bit weights at load time, so generation runs exactly like the other two models.
ADAPTERS = {"ours": "models/lora_main"}

# Fixed comparison rules (frozen after the pilot on 2026-12-06).
SYSTEM_PROMPT = (
    "You are a careful math assistant. Solve the problem step by step. "
    "On the last line, write exactly: Final answer: <number>"
)
GEN_SETTINGS = {"do_sample": False, "max_new_tokens": 512}

NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


# ---------------------------------------------------------------- answers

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
    """
    Return (number, method). Tries, in order:
      final_answer_line  the number after the last "Final answer:" (what we asked for)
      boxed              the number inside the last \\boxed{...} (LaTeX answer marker)
      last_number        the last number anywhere in the response
      unparseable        no number at all
    Strict scoring accepts only final_answer_line; lenient accepts all three.
    """
    m = re.findall(r"Final answer:\s*\**\s*(" + NUM + ")", text, flags=re.IGNORECASE)
    if m:
        return to_number(m[-1]), "final_answer_line"
    m = re.findall(r"\\boxed\{\s*(" + NUM + r")\s*\}", text)
    if m:
        return to_number(m[-1]), "boxed"
    nums = re.findall(NUM, text)
    if nums:
        return to_number(nums[-1]), "last_number"
    return None, "unparseable"


def is_correct(pred, ref):
    return pred is not None and ref is not None and abs(pred - ref) < 1e-6


def score(response, ref_num):
    """All scoring fields for one response."""
    pred, method = extract_answer(response)
    lenient = is_correct(pred, ref_num)
    strict = lenient and method == "final_answer_line"
    return {
        "predicted_answer": pred,
        "extraction_method": method,
        "correct_lenient": lenient,
        "correct_strict": strict,
    }


# ---------------------------------------------------------------- models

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


def load_model(name, device):
    repo = MODELS[name]
    print(f"\n=== Loading {name}: {repo} ===")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16)
    if name in ADAPTERS:
        import os
        if not os.path.exists(os.path.join(ADAPTERS[name], "adapter_config.json")):
            raise SystemExit(f"No trained adapter at {ADAPTERS[name]}/ yet. Download lora_main/ "
                             f"from Google Drive (MyDrive/grpo_football/lora_main) into models/ first.")
        from peft import PeftModel  # pip install peft
        model = PeftModel.from_pretrained(model, ADAPTERS[name]).merge_and_unload()
        print(f"Merged LoRA adapter from {ADAPTERS[name]}")
    model = model.to(device)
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


def generate_one(model, tok, question, device, system_prompt=SYSTEM_PROMPT):
    messages = [
        {"role": "system", "content": system_prompt},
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
