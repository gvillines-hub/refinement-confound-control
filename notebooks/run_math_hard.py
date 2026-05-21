"""
MATH dataset experiment - HARD MODE.

Same 3-step self-refinement structure, on the MATH dataset (harder than GSM8K).
MATH answers are often fractions or expressions; we extract the final boxed
answer or the last number.

Usage:
    python notebooks\run_math_hard.py --n_problems 50
    python notebooks\run_math_hard.py --n_problems 50 --seed 123
    python notebooks\run_math_hard.py --n_problems 50 --model_name meta-llama/Meta-Llama-3-8B-Instruct
    python notebooks\run_math_hard.py --n_problems 50 --model_name google/gemma-2-9b-it
"""

import sys
import os
import re
import json
import argparse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
import numpy as np
from datasets import load_dataset

from hidden_state_capture import HiddenStateCapture
from model_utils import load_model_and_tokenizer


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

DEFAULT_N_PROBLEMS = 50
MAX_NEW_TOKENS_HARD = 50
MAX_NEW_TOKENS_NORMAL = 500
MAX_NEW_TOKENS_FINAL = 80

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def model_short_name(model_name: str) -> str:
    short = model_name.split("/")[-1].lower()
    for suffix in ("-instruct", "-it", "-chat", "-meta"):
        short = short.replace(suffix, "")
    if short.startswith("meta-"):
        short = short[5:]
    return short


def load_math_dataset():
    """Try to load MATH dataset. Falls back through several common HF paths."""
    candidates = [
        ("hendrycks/competition_math", None, "test"),
        ("lighteval/MATH", "all", "test"),
        ("EleutherAI/hendrycks_math", "algebra", "test"),
    ]
    for path, config, split in candidates:
        try:
            print(f"Trying: {path} (config={config}, split={split})")
            if config:
                return load_dataset(path, config, split=split), path
            return load_dataset(path, split=split), path
        except Exception as e:
            print(f"  Failed: {type(e).__name__}: {str(e)[:100]}")
            continue
    raise RuntimeError("Could not load any MATH dataset variant. Try installing/loading manually.")


def extract_boxed_answer(text: str):
    """Extract content from \\boxed{...} in MATH-style answers."""
    match = re.search(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if match:
        return match.group(1).strip()
    return None


def extract_final_answer(text: str):
    """Extract final answer from response. Tries boxed, then last number, then last short phrase."""
    boxed = extract_boxed_answer(text)
    if boxed is not None:
        return boxed
    # Try last number (including fractions)
    fracs = re.findall(r"-?\d+/-?\d+", text)
    if fracs:
        return fracs[-1]
    nums = re.findall(r"-?\d+\.?\d*", text.replace(",", ""))
    if nums:
        return nums[-1]
    return text.strip().split("\n")[-1].strip()[:80]


def normalize_math_answer(answer: str) -> str:
    """Normalize a math answer for comparison."""
    if answer is None:
        return ""
    s = str(answer).strip()
    s = s.strip("$").strip()
    s = re.sub(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", r"\1/\2", s)
    s = re.sub(r"\\dfrac\{(-?\d+)\}\{(-?\d+)\}", r"\1/\2", s)
    s = s.replace(" ", "").replace(",", "").lower()
    return s


def answers_match(a: str, b: str) -> bool:
    if a is None or b is None:
        return False
    a_norm = normalize_math_answer(a)
    b_norm = normalize_math_answer(b)
    if a_norm == b_norm:
        return True
    try:
        a_val = eval_math_fraction(a_norm)
        b_val = eval_math_fraction(b_norm)
        if a_val is not None and b_val is not None:
            return abs(a_val - b_val) < 1e-4
    except Exception:
        pass
    return False


def eval_math_fraction(s: str):
    try:
        return float(s)
    except ValueError:
        pass
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 2:
            try:
                return float(parts[0]) / float(parts[1])
            except (ValueError, ZeroDivisionError):
                return None
    return None


def numeric_error_magnitude(predicted: str, ground_truth: str) -> float:
    p_val = eval_math_fraction(normalize_math_answer(predicted))
    g_val = eval_math_fraction(normalize_math_answer(ground_truth))
    if p_val is None or g_val is None:
        return np.nan
    if g_val == 0:
        return abs(p_val)
    return abs(p_val - g_val) / max(abs(g_val), 1.0)


# ============================================================
# Generation + capture
# ============================================================

def generate(model, tokenizer, messages, max_new_tokens):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    response = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


def capture_final_state(model, tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    capture = HiddenStateCapture(model, layer_attr_path="model.layers")
    capture.enable(token_strategy="last")
    with torch.no_grad():
        _ = model(**inputs)
    capture.disable()
    return capture.get_within_pass_trajectory(pass_idx=0)


HARD_STEP1_INSTRUCTION = (
    "\n\nGive ONLY the final answer. Use \\boxed{ANSWER} format. "
    "Do not show any work or reasoning."
)

CRITIQUE_PROMPT = (
    "Now work through this problem carefully step by step to check if your answer is correct. "
    "Show your reasoning."
)

FINAL_PROMPT = (
    "Based on your reasoning above, give your final answer in \\boxed{ANSWER} format."
)


def run_refinement(model, tokenizer, question: str) -> dict:
    messages = [{"role": "user", "content": question + HARD_STEP1_INSTRUCTION}]
    resp1 = generate(model, tokenizer, messages, MAX_NEW_TOKENS_HARD)
    messages.append({"role": "assistant", "content": resp1})
    state1 = capture_final_state(model, tokenizer, messages)

    messages.append({"role": "user", "content": CRITIQUE_PROMPT})
    resp2 = generate(model, tokenizer, messages, MAX_NEW_TOKENS_NORMAL)
    messages.append({"role": "assistant", "content": resp2})
    state2 = capture_final_state(model, tokenizer, messages)

    messages.append({"role": "user", "content": FINAL_PROMPT})
    resp3 = generate(model, tokenizer, messages, MAX_NEW_TOKENS_FINAL)
    messages.append({"role": "assistant", "content": resp3})
    state3 = capture_final_state(model, tokenizer, messages)

    return {
        "step1_response": resp1,
        "step2_response": resp2,
        "step3_response": resp3,
        "within_pass_stack": np.stack([state1, state2, state3]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_problems", type=int, default=DEFAULT_N_PROBLEMS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME,
                        help="HuggingFace model name. Default: Qwen/Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    short = model_short_name(args.model_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = DATA_DIR / f"math_hard_{short}_run_{timestamp}"
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_dir}\n")
    print(f"MODEL: {args.model_name}\n")

    dataset, dataset_path = load_math_dataset()
    print(f"Loaded MATH dataset from: {dataset_path}, {len(dataset)} problems")

    rng = np.random.RandomState(args.seed)
    indices = rng.choice(len(dataset), args.n_problems, replace=False)
    print(f"Sampled {args.n_problems} problems (seed={args.seed})\n")

    # Detect field names (MATH datasets vary)
    sample = dataset[int(indices[0])]
    if "problem" in sample:
        question_field = "problem"
    elif "question" in sample:
        question_field = "question"
    else:
        question_field = list(sample.keys())[0]
    if "solution" in sample:
        answer_field = "solution"
    elif "answer" in sample:
        answer_field = "answer"
    else:
        answer_field = [k for k in sample.keys() if k != question_field][0]
    print(f"Using fields: question='{question_field}', answer='{answer_field}'\n")

    model, tokenizer, info = load_model_and_tokenizer(args.model_name)
    print(f"Loaded. Family={info['family']}, N_layers={info['n_layers']}, "
          f"Hidden_dim={info['hidden_dim']}, VRAM={torch.cuda.memory_allocated(0) / 1e9:.2f} GB\n")

    results = []
    start_time = datetime.now()
    step1_correct_count = 0
    step3_correct_count = 0

    for i, dataset_idx in enumerate(indices):
        problem = dataset[int(dataset_idx)]
        question = problem[question_field]
        ground_truth_full = problem[answer_field]
        ground_truth = extract_boxed_answer(ground_truth_full) or extract_final_answer(ground_truth_full)

        print(f"--- Problem {i+1}/{args.n_problems} (idx={dataset_idx}) ---")
        print(f"Q: {question[:120]}{'...' if len(question) > 120 else ''}")

        try:
            output = run_refinement(model, tokenizer, question)

            step1_answer = extract_final_answer(output["step1_response"])
            step3_answer = extract_final_answer(output["step3_response"])

            step1_correct = answers_match(step1_answer, ground_truth)
            step3_correct = answers_match(step3_answer, ground_truth)
            step1_error = numeric_error_magnitude(step1_answer, ground_truth)
            step3_error = numeric_error_magnitude(step3_answer, ground_truth)

            if step1_correct:
                step1_correct_count += 1
            if step3_correct:
                step3_correct_count += 1

            if step1_correct and step3_correct:
                category = "stable_correct"
            elif not step1_correct and step3_correct:
                category = "recovered"
            elif step1_correct and not step3_correct:
                category = "degraded"
            else:
                category = "stable_wrong"

            traj_file = traj_dir / f"problem_{i:04d}.npz"
            np.savez_compressed(
                traj_file,
                within_pass_stack=output["within_pass_stack"].astype(np.float16),
            )

            results.append({
                "problem_idx": i,
                "dataset_idx": int(dataset_idx),
                "question": question[:500],
                "ground_truth": str(ground_truth),
                "step1_response": output["step1_response"],
                "step2_response": output["step2_response"],
                "step3_response": output["step3_response"],
                "step1_extracted": step1_answer,
                "step3_extracted": step3_answer,
                "step1_correct": step1_correct,
                "step3_correct": step3_correct,
                "step1_error_magnitude": step1_error if not np.isnan(step1_error) else "",
                "step3_error_magnitude": step3_error if not np.isnan(step3_error) else "",
                "category": category,
                "correct": step3_correct,
                "trajectory_file": str(traj_file.relative_to(run_dir)),
            })

            print(f"   Truth: {ground_truth} | S1: {step1_answer}({step1_correct}) S3: {step3_answer}({step3_correct}) | {category}")

        except Exception as e:
            print(f"   FAILED: {e}")
            results.append({
                "problem_idx": i,
                "dataset_idx": int(dataset_idx),
                "question": question[:500],
                "error": str(e),
            })

        elapsed = (datetime.now() - start_time).total_seconds()
        per_problem = elapsed / (i + 1)
        remaining = per_problem * (args.n_problems - i - 1)
        s1_acc = step1_correct_count / (i + 1)
        s3_acc = step3_correct_count / (i + 1)
        print(f"   Elapsed: {elapsed:.0f}s | S1: {s1_acc:.1%} | S3: {s3_acc:.1%} | ETA: {remaining:.0f}s\n")

    n_step1 = sum(1 for r in results if r.get("step1_correct", False))
    n_step3 = sum(1 for r in results if r.get("step3_correct", False))
    n_failed = sum(1 for r in results if "error" in r)
    categories = {}
    for r in results:
        cat = r.get("category", "error")
        categories[cat] = categories.get(cat, 0) + 1

    metadata = {
        "model": args.model_name,
        "model_short": short,
        "model_family": info["family"],
        "n_layers": info["n_layers"],
        "hidden_dim": info["hidden_dim"],
        "dataset": dataset_path,
        "mode": "HARD - boxed-only step 1",
        "n_problems": args.n_problems,
        "seed": args.seed,
        "timestamp": timestamp,
        "step1_correct": n_step1,
        "step3_correct": n_step3,
        "n_failed": n_failed,
        "step1_accuracy": n_step1 / args.n_problems,
        "step3_accuracy": n_step3 / args.n_problems,
        "categories": categories,
        "elapsed_seconds": (datetime.now() - start_time).total_seconds(),
    }
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    import csv
    csv_path = run_dir / "results.csv"
    fieldnames = ["problem_idx", "dataset_idx", "ground_truth",
                  "step1_extracted", "step3_extracted",
                  "step1_correct", "step3_correct", "correct", "category",
                  "step1_error_magnitude", "step3_error_magnitude",
                  "trajectory_file", "question",
                  "step1_response", "step2_response", "step3_response", "error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print("=" * 60)
    print("MATH EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"  Model:           {args.model_name}")
    print(f"  Total problems:  {args.n_problems}")
    print(f"  Step 1 accuracy: {n_step1}/{args.n_problems} ({metadata['step1_accuracy']:.1%})")
    print(f"  Step 3 accuracy: {n_step3}/{args.n_problems} ({metadata['step3_accuracy']:.1%})")
    print(f"  Categories:")
    for cat in ["stable_correct", "recovered", "degraded", "stable_wrong"]:
        n = categories.get(cat, 0)
        print(f"    {cat}: {n} ({100*n/args.n_problems:.1f}%)")
    print(f"  Output: {run_dir}")


if __name__ == "__main__":
    main()
