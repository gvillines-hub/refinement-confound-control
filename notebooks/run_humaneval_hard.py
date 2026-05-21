"""
HumanEval experiment - HARD MODE.

Same 3-step self-refinement structure, on the HumanEval coding benchmark.
Step 1: model writes function with no thinking/comments allowed.
Step 2: model reviews its own code.
Step 3: model produces final version.

Grading: execute the generated code against the provided test cases.

For continuous error magnitude, we use fraction of test cases failed (0 = all pass,
1 = all fail). This gives a continuous signal rather than just pass/fail.

Usage:
    python notebooks\run_humaneval_hard.py --n_problems 50
    python notebooks\run_humaneval_hard.py --n_problems 50 --seed 123
    python notebooks\run_humaneval_hard.py --n_problems 50 --model_name meta-llama/Meta-Llama-3-8B-Instruct
    python notebooks\run_humaneval_hard.py --n_problems 50 --model_name google/gemma-2-9b-it
"""

import sys
import os
import re
import json
import argparse
import contextlib
import io
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
import numpy as np
from datasets import load_dataset

from hidden_state_capture import HiddenStateCapture
from model_utils import load_model_and_tokenizer


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DATASET_NAME = "openai_humaneval"

DEFAULT_N_PROBLEMS = 50
MAX_NEW_TOKENS_HARD = 250
MAX_NEW_TOKENS_NORMAL = 600
MAX_NEW_TOKENS_FINAL = 300
EXECUTION_TIMEOUT_SECONDS = 5

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def model_short_name(model_name: str) -> str:
    short = model_name.split("/")[-1].lower()
    for suffix in ("-instruct", "-it", "-chat", "-meta"):
        short = short.replace(suffix, "")
    if short.startswith("meta-"):
        short = short[5:]
    return short


# ============================================================
# Code extraction and execution
# ============================================================

def extract_code(text: str, function_name: str = None) -> str:
    """Extract Python code from the model's response."""
    # Accepts ```python, ```py, or just ```
    fence_match = re.search(r"```(?:python|py)?\n?(.*?)```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    if function_name:
        def_pattern = rf"def\s+{re.escape(function_name)}\s*\("
        match = re.search(def_pattern, text)
        if match:
            return text[match.start():].strip()
    def_match = re.search(r"def\s+\w+\s*\(", text)
    if def_match:
        return text[def_match.start():].strip()
    return text.strip()


def run_test_with_timeout(code_str: str, timeout: int = EXECUTION_TIMEOUT_SECONDS):
    """Execute code with timeout using a thread (Windows-compatible).

    Returns (passed: bool, error_msg: str).
    """
    import threading
    result = {"passed": False, "error": "TIMEOUT"}

    def worker():
        try:
            namespace = {}
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(code_str, namespace)
            result["passed"] = True
            result["error"] = ""
        except Exception as e:
            result["passed"] = False
            result["error"] = f"{type(e).__name__}: {str(e)[:200]}"

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return False, "TIMEOUT"
    return result["passed"], result["error"]


def parse_test_cases(test_code: str, entry_point: str) -> list:
    assertions = []
    in_check_fn = False
    for line in test_code.split("\n"):
        stripped = line.strip()
        if stripped.startswith("def check"):
            in_check_fn = True
            continue
        if in_check_fn and stripped.startswith("assert"):
            assertions.append(stripped)
    return assertions


def grade_humaneval(generated_code: str, test_code: str, entry_point: str) -> tuple:
    assertions = parse_test_cases(test_code, entry_point)
    if not assertions:
        full_code = f"{generated_code}\n\n{test_code}\n\ncheck({entry_point})"
        passed, err = run_test_with_timeout(full_code)
        return (1 if passed else 0), 1, (1.0 if passed else 0.0), err

    n_passed = 0
    errors = []
    for assertion in assertions:
        test_snippet = f"{generated_code}\n\ncandidate = {entry_point}\n{assertion}"
        passed, err = run_test_with_timeout(test_snippet)
        if passed:
            n_passed += 1
        else:
            errors.append(err)
    pass_rate = n_passed / len(assertions) if assertions else 0.0
    error_msg = errors[0] if errors else ""
    return n_passed, len(assertions), pass_rate, error_msg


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
    "\n\nWrite ONLY the function implementation. No comments, no docstrings, "
    "no explanations. Just the code. Do not think through the problem first - "
    "just write your first attempt directly. Use ```python code blocks."
)

CRITIQUE_PROMPT = (
    "Now carefully review the code you just wrote. Walk through the logic step "
    "by step. Check for off-by-one errors, edge cases, and incorrect logic. "
    "If you find issues, explain what they are."
)

FINAL_PROMPT = (
    "Based on your review, write the final corrected version of the function. "
    "Use ```python code blocks. Output only the function."
)


def run_refinement(model, tokenizer, prompt: str, entry_point: str) -> dict:
    initial_question = (
        f"Complete the following Python function:\n\n```python\n{prompt}\n```"
    )

    messages = [{"role": "user", "content": initial_question + HARD_STEP1_INSTRUCTION}]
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
        "step1_code": extract_code(resp1, entry_point),
        "step3_code": extract_code(resp3, entry_point),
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
    run_dir = DATA_DIR / f"humaneval_hard_{short}_run_{timestamp}"
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_dir}\n")
    print(f"MODEL: {args.model_name}")
    print("MODE: HARD - step 1 forced to no-thinking code\n")

    print(f"Loading {DATASET_NAME}...")
    dataset = load_dataset(DATASET_NAME, split="test")
    print(f"Loaded {len(dataset)} problems")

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
        prompt = problem["prompt"]
        test = problem["test"]
        entry_point = problem["entry_point"]

        print(f"--- Problem {i+1}/{args.n_problems} (task_id={problem.get('task_id', dataset_idx)}) ---")
        print(f"Function: {entry_point}")

        try:
            output = run_refinement(model, tokenizer, prompt, entry_point)

            n1_pass, n1_tot, s1_pass_rate, s1_err = grade_humaneval(
                output["step1_code"], test, entry_point
            )
            n3_pass, n3_tot, s3_pass_rate, s3_err = grade_humaneval(
                output["step3_code"], test, entry_point
            )

            step1_correct = (s1_pass_rate == 1.0)
            step3_correct = (s3_pass_rate == 1.0)
            step1_error = 1.0 - s1_pass_rate
            step3_error = 1.0 - s3_pass_rate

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
                "task_id": problem.get("task_id", ""),
                "entry_point": entry_point,
                "question": prompt[:500],
                "ground_truth": "all tests pass",
                "step1_response": output["step1_response"],
                "step2_response": output["step2_response"],
                "step3_response": output["step3_response"],
                "step1_code": output["step1_code"][:1000],
                "step3_code": output["step3_code"][:1000],
                "step1_extracted": f"{n1_pass}/{n1_tot}",
                "step3_extracted": f"{n3_pass}/{n3_tot}",
                "step1_correct": step1_correct,
                "step3_correct": step3_correct,
                "step1_pass_rate": s1_pass_rate,
                "step3_pass_rate": s3_pass_rate,
                "step1_error_magnitude": step1_error,
                "step3_error_magnitude": step3_error,
                "step1_n_tests": n1_tot,
                "step3_n_tests": n3_tot,
                "step1_err_msg": s1_err[:200],
                "step3_err_msg": s3_err[:200],
                "category": category,
                "correct": step3_correct,
                "trajectory_file": str(traj_file.relative_to(run_dir)),
            })

            print(f"   S1: {n1_pass}/{n1_tot} ({s1_pass_rate:.0%}) S3: {n3_pass}/{n3_tot} ({s3_pass_rate:.0%}) | {category}")

        except Exception as e:
            print(f"   FAILED: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "problem_idx": i,
                "dataset_idx": int(dataset_idx),
                "task_id": problem.get("task_id", ""),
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
        "dataset": DATASET_NAME,
        "mode": "HARD - no-thinking step 1 code",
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
    fieldnames = ["problem_idx", "dataset_idx", "task_id", "entry_point", "ground_truth",
                  "step1_extracted", "step3_extracted",
                  "step1_correct", "step3_correct", "correct", "category",
                  "step1_pass_rate", "step3_pass_rate",
                  "step1_error_magnitude", "step3_error_magnitude",
                  "step1_n_tests", "step3_n_tests",
                  "step1_err_msg", "step3_err_msg",
                  "trajectory_file", "question",
                  "step1_code", "step3_code",
                  "step1_response", "step2_response", "step3_response", "error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print("=" * 60)
    print("HUMANEVAL EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"  Model:           {args.model_name}")
    print(f"  Total problems:  {args.n_problems}")
    print(f"  Step 1 pass@1:   {n_step1}/{args.n_problems} ({metadata['step1_accuracy']:.1%})")
    print(f"  Step 3 pass@1:   {n_step3}/{args.n_problems} ({metadata['step3_accuracy']:.1%})")
    print(f"  Categories:")
    for cat in ["stable_correct", "recovered", "degraded", "stable_wrong"]:
        n = categories.get(cat, 0)
        print(f"    {cat}: {n} ({100*n/args.n_problems:.1f}%)")
    print(f"  Failed: {n_failed}")
    print(f"  Output: {run_dir}")


if __name__ == "__main__":
    main()
