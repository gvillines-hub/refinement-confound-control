"""
HumanEval subset-correlation check.

QUESTION THIS ANSWERS
---------------------
The cross-model analyzer found a strong NEGATIVE correlation between
rotation_s2_to_s3 and step-1 error on HumanEval (Llama-3: rho=-0.40, p<1e-4;
Qwen: rho=-0.20, p=0.013). But on HumanEval both models barely self-refine
at all (recovered ~ degraded ~ a few percent). When net refinement is near
zero, a strong rho is suspicious -- it may be a metric artifact rather than
a signature of productive self-refinement.

This script recomputes the rotation-vs-error correlation SEPARATELY on:
  - "refinement-active" problems: category in {recovered, degraded}
        (the answer actually changed between step 1 and step 3)
  - "stable" problems: category in {stable_correct, stable_wrong}
        (the answer did NOT change)

If the negative signal is real self-refinement geometry, it should be
present (and ideally stronger) on the refinement-active subset. If it is
entirely an artifact of the large stable-wrong mass, it will live in the
stable subset and vanish (or flip) on the refinement-active subset.

It runs the same split for GSM8K and MATH as positive controls, so you can
see what a "real" reasoning-task signal looks like under the same split.

USAGE
-----
    python notebooks\\humaneval_subset_check.py
    python notebooks\\humaneval_subset_check.py --task humaneval --model llama-3-8b
    python notebooks\\humaneval_subset_check.py --layer 12

By default it processes every (task, model) pair it can find and prints a
table. The metric and the per-problem error definition are matched to the
main analyzer so the pooled numbers reproduce.
"""

import sys
import os
import re
import csv
import json
import argparse
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ============================================================
# Metric: rotation_s2_to_s3 at a given layer
# ============================================================

def rotation_s2_to_s3_at_layer(within_pass_stack: np.ndarray, layer: int,
                               eps: float = 1e-8) -> float:
    """Turning angle (radians) between the step1->step2 and step2->step3
    displacement vectors, at one layer.

    within_pass_stack: (3, n_layers, hidden_dim)  -- the 3 steps stacked.
    layer: layer index.

    This is the across-step rotation metric the main analyzer correlates
    against step-1 error. Larger angle = the hidden state changed direction
    more between the critique and the final answer.
    """
    s1 = within_pass_stack[0, layer, :].astype(np.float64)
    s2 = within_pass_stack[1, layer, :].astype(np.float64)
    s3 = within_pass_stack[2, layer, :].astype(np.float64)
    d1 = s2 - s1   # step1 -> step2 displacement
    d2 = s3 - s2   # step2 -> step3 displacement
    n1 = np.linalg.norm(d1)
    n2 = np.linalg.norm(d2)
    if n1 < eps or n2 < eps:
        return np.nan
    cos = np.dot(d1, d2) / (n1 * n2)
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.arccos(cos))


# ============================================================
# Per-problem step-1 error
# ============================================================

def _to_float(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def step1_rel_error_numeric(row: dict):
    """Relative error of the step-1 answer for numeric tasks (GSM8K, MATH).

    |step1 - truth| / max(|truth|, 1). Matches the analyzer's continuous
    target. Returns None when the answer can't be parsed.
    """
    truth = _to_float(row.get("ground_truth"))
    step1 = _to_float(row.get("step1_extracted"))
    if truth is None or step1 is None:
        return None
    return abs(step1 - truth) / max(abs(truth), 1.0)


def step1_error_humaneval(row: dict):
    """Step-1 error for HumanEval.

    HumanEval has no numeric answer -- the run scripts report pass rates like
    "S1: 6/10". The results.csv stores step1_correct as a bool (all-tests-pass).
    The closest continuous analogue the analyzer can use is 1 - step1_pass_frac
    if a fractional column exists, else 1 - step1_correct.

    We look for a fractional column first; fall back to the binary.
    """
    for key in ("step1_pass_frac", "step1_passrate", "step1_frac"):
        v = _to_float(row.get(key))
        if v is not None:
            return 1.0 - v
    sc = row.get("step1_correct")
    if sc in ("True", "true", "1", True):
        return 0.0
    if sc in ("False", "false", "0", False):
        return 1.0
    return None


def get_step1_error(row: dict, task: str):
    if task == "humaneval":
        return step1_error_humaneval(row)
    return step1_rel_error_numeric(row)


# ============================================================
# Run discovery
# ============================================================

TASK_PREFIXES = {
    "gsm8k": "gsm8k_hard",
    "math": "math_hard",
    "humaneval": "humaneval_hard",
}


def discover_runs(task: str):
    """Return {model_short: [run_dir, ...]} for a task.

    Handles both legacy Qwen dirs (gsm8k_hard_run_*) and namespaced dirs
    (gsm8k_hard_<model>_run_*).
    """
    prefix = TASK_PREFIXES[task]
    runs = defaultdict(list)
    if not DATA_DIR.exists():
        return runs
    for d in sorted(DATA_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith(prefix + "_"):
            continue
        rest = d.name[len(prefix) + 1:]
        if rest.startswith("run_"):
            model = "qwen2.5-7b"          # legacy un-namespaced dir
        else:
            model = rest.split("_run_")[0]  # namespaced
        meta = d / "metadata.json"
        if meta.exists():
            try:
                model = json.loads(meta.read_text()).get("model_short", model)
            except Exception:
                pass
        runs[model].append(d)
    return runs


def load_run_rows(run_dir: Path):
    """Yield (row_dict, within_pass_stack) for each problem with a trajectory."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row.get("error"):
            continue
        traj_rel = row.get("trajectory_file")
        if not traj_rel:
            continue
        traj_path = run_dir / traj_rel
        if not traj_path.exists():
            continue
        try:
            with np.load(traj_path) as npz:
                stack = npz["within_pass_stack"]
        except Exception:
            continue
        if stack.ndim != 3 or stack.shape[0] != 3:
            continue
        yield row, stack


# ============================================================
# Correlation on a subset
# ============================================================

def spearman_safe(x, y):
    """Spearman rho/p with NaN handling. Returns (rho, p, n)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 8 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan, np.nan, n
    rho, p = stats.spearmanr(x, y)
    return float(rho), float(p), n


def analyze_pair(task: str, model: str, run_dirs, layer: int | None):
    """Pool all runs for one (task, model), split by category, correlate."""
    # Collect every problem: (rotation_at_layer or full-profile, error, category)
    records = []   # each: dict(stack, err, category)
    n_layers = None
    for rd in run_dirs:
        for row, stack in load_run_rows(rd):
            if n_layers is None:
                n_layers = stack.shape[1]
            err = get_step1_error(row, task)
            if err is None:
                continue
            category = row.get("category", "unknown")
            records.append({"stack": stack, "err": err, "category": category})

    if not records or n_layers is None:
        print(f"  {task:10s} {model:16s}  no usable problems")
        return None

    # Choose the layer to report at. If not given, pick the layer whose
    # ALL-problems correlation is strongest in absolute value -- that's the
    # analyzer's "peak layer" behaviour.
    def rotations_at(L):
        return np.array([rotation_s2_to_s3_at_layer(r["stack"], L)
                         for r in records])
    errs = np.array([r["err"] for r in records])

    if layer is None:
        best_L, best_abs = 0, -1.0
        for L in range(n_layers):
            rho, p, n = spearman_safe(rotations_at(L), errs)
            if np.isfinite(rho) and abs(rho) > best_abs:
                best_abs, best_L = abs(rho), L
        layer_used = best_L
    else:
        layer_used = min(layer, n_layers - 1)

    rot_all = rotations_at(layer_used)
    cats = np.array([r["category"] for r in records])

    active_mask = np.isin(cats, ["recovered", "degraded"])
    stable_mask = np.isin(cats, ["stable_correct", "stable_wrong"])

    rho_all, p_all, n_all = spearman_safe(rot_all, errs)
    rho_act, p_act, n_act = spearman_safe(rot_all[active_mask], errs[active_mask])
    rho_stb, p_stb, n_stb = spearman_safe(rot_all[stable_mask], errs[stable_mask])

    def fmt(rho, p, n):
        if not np.isfinite(rho):
            return f"   n/a (n={n})"
        star = "*" if (np.isfinite(p) and p < 0.05) else " "
        return f"{rho:+.3f} p={p:.4f}{star} (n={n})"

    print(f"  {task:10s} {model:16s}  L={layer_used:>2d}")
    print(f"      all problems        {fmt(rho_all, p_all, n_all)}")
    print(f"      refinement-active   {fmt(rho_act, p_act, n_act)}   "
          f"[recovered+degraded]")
    print(f"      stable only         {fmt(rho_stb, p_stb, n_stb)}   "
          f"[stable_correct+stable_wrong]")

    # Interpretation hint
    if np.isfinite(rho_all) and np.isfinite(rho_act):
        if abs(rho_all) > 0.15 and (not np.isfinite(p_act) or p_act > 0.05):
            print(f"      -> signal does NOT survive on refinement-active "
                  f"subset; likely driven by the stable mass (metric artifact "
                  f"risk).")
        elif np.isfinite(p_act) and p_act < 0.05 and \
                np.sign(rho_act) == np.sign(rho_all):
            print(f"      -> signal SURVIVES on refinement-active subset; "
                  f"consistent with real self-refinement geometry.")
        else:
            print(f"      -> ambiguous; inspect distributions before "
                  f"concluding.")
    print()

    return {
        "task": task, "model": model, "layer": layer_used,
        "rho_all": rho_all, "p_all": p_all, "n_all": n_all,
        "rho_active": rho_act, "p_active": p_act, "n_active": n_act,
        "rho_stable": rho_stb, "p_stable": p_stb, "n_stable": n_stb,
    }


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["gsm8k", "math", "humaneval", "all"],
                    default="all")
    ap.add_argument("--model", default="all",
                    help="model_short to restrict to, or 'all'")
    ap.add_argument("--layer", type=int, default=None,
                    help="fixed layer index; default = per-pair peak layer")
    ap.add_argument("--out", default=None,
                    help="optional CSV path for the summary table")
    args = ap.parse_args()

    tasks = ["gsm8k", "math", "humaneval"] if args.task == "all" else [args.task]

    print("=" * 70)
    print("SUBSET-CORRELATION CHECK: rotation_s2_to_s3 vs step-1 error")
    print("=" * 70)
    print("Splitting each (task, model) by whether the answer actually")
    print("changed between step 1 and step 3.")
    print()

    summary = []
    for task in tasks:
        runs = discover_runs(task)
        if args.model != "all":
            runs = {m: v for m, v in runs.items() if m == args.model}
        if not runs:
            print(f"[{task}] no runs found")
            continue
        print(f"--- TASK: {task.upper()} ---")
        for model in sorted(runs):
            res = analyze_pair(task, model, runs[model], args.layer)
            if res:
                summary.append(res)

    if args.out and summary:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print(f"Summary table written to {args.out}")

    print("READING THE RESULT")
    print("-" * 70)
    print("HumanEval Llama-3: if 'all problems' is strongly negative but")
    print("'refinement-active' is n/a or non-significant, the headline")
    print("HumanEval correlation is an artifact of the stable-wrong mass,")
    print("not a self-refinement signal -- keep it out of the writeup or")
    print("frame it explicitly as a non-refinement effect.")
    print("Compare against GSM8K/MATH, where the signal should survive on")
    print("the refinement-active subset.")


if __name__ == "__main__":
    main()
