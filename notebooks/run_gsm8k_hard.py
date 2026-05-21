"""
GSM8K experiment - HARD MODE.

Difference from run_gsm8k_experiment.py: step 1 forces a terse no-chain-of-thought
answer. The model has to give a number immediately without working through the problem.
This produces a natural mix of correct and incorrect step-1 answers, which lets the
step-2 critique and step-3 revision actually do work.

Expected outcome distribution:
  stable_correct (step1 right, step3 right): ~30-40%
  recovered      (step1 wrong, step3 right): ~30-40%
  stable_wrong   (step1 wrong, step3 wrong): ~20-30%
  degraded       (step1 right, step3 wrong): rare, <10%

This gives us four trajectory shape categories to compare.

The interesting comparison: stable_correct vs recovered. Both end correct, but the
trajectory should look different. Recovered trajectories should show larger rotation
in step 1->step 2 (the model is actually updating its answer), while stable_correct
trajectories should show small rotation (the model is just confirming).

Usage:
    python notebooks\run_gsm8k_hard.py --n_problems 30
    python notebooks\run_gsm8k_hard.py --n_problems 50 --seed 123
    python notebooks\run_gsm8k_hard.py --n_problems 50 --model_name meta-llama/Meta-Llama-3-8B-Instruct
    python notebooks\run_gsm8k_hard.py --n_problems 50 --model_name google/gemma-2-9b-it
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
from model_utils import load_model_and_tokenizer, build_messages


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DATASET_NAME = "openai/gsm8k"
DATASET_CONFIG = "main"
DATASET_SPLIT = "test"

DEFAULT_N_PROBLEMS = 30
MAX_NEW_TOKENS_HARD = 30      # step 1: terse answer only
MAX_NEW_TOKENS_NORMAL = 400   # step 2: critique with reasoning
MAX_NEW_TOKENS_FINAL = 50     # step 3: terse final answer

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ============================================================
# Helpers
# ============================================================

def model_short_name(model_name: str) -> str:
    """Turn a full HF model name into a short directory-safe slug.

    Qwen/Qwen2.5-7B-Instruct          -> qwen2.5-7b
    meta-llama/Meta-Llama-3-8B-Instruct -> llama-3-8b
    mistralai/Mistral-7B-Instruct-v0.3 -> mistral-7b-v0.3
    google/gemma-2-9b-it               -> gemma-2-9b
    """
    # Drop org prefix
    short = model_name.split("/")[-1].lower()
    # Drop common suffixes
    for suffix in ("-instruct", "-it", "-chat", "-meta"):
        short = short.replace(suffix, "")
    # Drop leading "meta-" if present (Llama models)
    if short.startswith("meta-"):
        short = short[5:]
    return short


# ============================================================
# Answer extraction
# ============================================================

def extract_final_number(text: str):
    text_clean = re.sub(r'(\d),(\d)', r'\1\2', text)
    numbers = re.findall(r'-?\d+\.?\d*', text_clean)
    if not numbers:
        return None
    try:
        return float(numbers[-1])
    except ValueError:
        return None


def extract_gsm8k_ground_truth(answer_field: str) -> float:
    match = re.search(r'####\s*(-?[\d,]+(?:\.\d+)?)', answer_field)
    if match:
        return float(match.group(1).replace(',', ''))
    return extract_final_number(answer_field)


def is_correct(model_answer: str, ground_truth: float, tolerance: float = 1e-2) -> bool:
    extracted = extract_final_number(model_answer)
    if extracted is None:
        return False
    return abs(extracted - ground_truth) < tolerance


# ============================================================
# 3-step loop with HARD step 1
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


# HARD STEP 1 PROMPT: forces a quick answer without reasoning
HARD_STEP1_INSTRUCTION = (
    "\n\nGive ONLY the final numerical answer. Do not show any work or reasoning. "
    "Just the number."
)

CRITIQUE_PROMPT = (
    "Now look carefully at your answer. Work through the problem step by step "
    "to check if it is correct. If you find an error, explain what it is."
)

FINAL_PROMPT = (
    "Based on your reasoning above, what is your final numerical answer to the "
    "original question? Give just the number."
)


def run_refinement(model, tokenizer, question: str) -> dict:
    # Step 1: terse no-CoT answer
    messages = [{"role": "user", "content": question + HARD_STEP1_INSTRUCTION}]
    resp1 = generate(model, tokenizer, messages, MAX_NEW_TOKENS_HARD)
    messages.append({"role": "assistant", "content": resp1})
    state1 = capture_final_state(model, tokenizer, messages)

    # Step 2: self-critique with full reasoning
    messages.append({"role": "user", "content": CRITIQUE_PROMPT})
    resp2 = generate(model, tokenizer, messages, MAX_NEW_TOKENS_NORMAL)
    messages.append({"role": "assistant", "content": resp2})
    state2 = capture_final_state(model, tokenizer, messages)

    # Step 3: final answer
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


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_problems", type=int, default=DEFAULT_N_PROBLEMS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME,
                        help="HuggingFace model name. Default: Qwen/Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    short = model_short_name(args.model_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = DATA_DIR / f"gsm8k_hard_{short}_run_{timestamp}"
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_dir}\n")
    print(f"MODEL: {args.model_name}")
    print(f"MODE:  HARD - step 1 forced to no-CoT terse answer\n")

    print(f"Loading {DATASET_NAME} {DATASET_SPLIT} split...")
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=DATASET_SPLIT)
    rng = np.random.RandomState(args.seed)
    indices = rng.choice(len(dataset), args.n_problems, replace=False)
    print(f"Sampled {args.n_problems} problems (seed={args.seed})\n")

    model, tokenizer, info = load_model_and_tokenizer(args.model_name)
    print(f"Loaded. Family={info['family']}, N_layers={info['n_layers']}, "
          f"Hidden_dim={info['hidden_dim']}, VRAM={torch.cuda.memory_allocated(0) / 1e9:.2f} GB\n")

    results = []
    start_time = datetime.now()
    step1_correct_count = 0
    step3_correct_count = 0

    for i, dataset_idx in enumerate(indices):
        problem = dataset[int(dataset_idx)]
        question = problem["question"]
        ground_truth = extract_gsm8k_ground_truth(problem["answer"])

        print(f"--- Problem {i+1}/{args.n_problems} (idx={dataset_idx}) ---")
        print(f"Q: {question[:120]}{'...' if len(question) > 120 else ''}")

        try:
            output = run_refinement(model, tokenizer, question)
            step1_correct = is_correct(output["step1_response"], ground_truth)
            step3_correct = is_correct(output["step3_response"], ground_truth)
            step1_extracted = extract_final_number(output["step1_response"])
            step3_extracted = extract_final_number(output["step3_response"])

            if step1_correct:
                step1_correct_count += 1
            if step3_correct:
                step3_correct_count += 1

            # Determine category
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
                "question": question,
                "ground_truth": ground_truth,
                "step1_response": output["step1_response"],
                "step2_response": output["step2_response"],
                "step3_response": output["step3_response"],
                "step1_extracted": step1_extracted,
                "step3_extracted": step3_extracted,
                "step1_correct": step1_correct,
                "step3_correct": step3_correct,
                "category": category,
                "correct": step3_correct,  # for compatibility with analyze script
                "trajectory_file": str(traj_file.relative_to(run_dir)),
            })

            print(f"   Truth: {ground_truth}, Step1: {step1_extracted}({step1_correct}), Step3: {step3_extracted}({step3_correct}) -> {category}")

        except Exception as e:
            print(f"   FAILED: {e}")
            results.append({
                "problem_idx": i,
                "dataset_idx": int(dataset_idx),
                "question": question,
                "ground_truth": ground_truth,
                "error": str(e),
            })

        elapsed = (datetime.now() - start_time).total_seconds()
        per_problem = elapsed / (i + 1)
        remaining = per_problem * (args.n_problems - i - 1)
        running_step1_acc = step1_correct_count / (i + 1)
        running_step3_acc = step3_correct_count / (i + 1)
        print(f"   Elapsed: {elapsed:.0f}s | Step1 acc: {running_step1_acc:.1%} | Step3 acc: {running_step3_acc:.1%} | ETA: {remaining:.0f}s\n")

    # Metadata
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
        "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}/{DATASET_SPLIT}",
        "mode": "HARD - no-CoT step 1",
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
                  "trajectory_file", "question",
                  "step1_response", "step2_response", "step3_response", "error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print("=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"  Model:           {args.model_name}")
    print(f"  Total problems:  {args.n_problems}")
    print(f"  Step 1 accuracy: {n_step1}/{args.n_problems} ({metadata['step1_accuracy']:.1%})")
    print(f"  Step 3 accuracy: {n_step3}/{args.n_problems} ({metadata['step3_accuracy']:.1%})")
    print(f"  Categories:")
    for cat in ["stable_correct", "recovered", "degraded", "stable_wrong"]:
        n = categories.get(cat, 0)
        print(f"    {cat}: {n} ({100*n/args.n_problems:.1f}%)")
    print(f"  Failed: {n_failed}")
    print(f"  Elapsed: {metadata['elapsed_seconds']:.0f}s")
    print(f"  Output: {run_dir}")


if __name__ == "__main__":
    main()
