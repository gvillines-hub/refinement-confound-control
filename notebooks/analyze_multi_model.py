"""
Cross-model trajectory geometry analyzer.

For each (task, model) combination found in data/, computes the per-layer
Spearman correlation between rotation_s2_to_s3 and step1 error magnitude.

Compared to analyze_all_tasks.py:
  - Works with model-namespaced directories (gsm8k_hard_<model>_run_<ts>)
  - Falls back gracefully to legacy format (gsm8k_hard_run_<ts>) for old Qwen data
  - Groups results by (task, model) and produces cross-model comparison
  - Key new plot: layer profiles normalized to relative depth (0-1)

Output:
  - results/multi_model_<ts>/per_model_profiles.csv  - full layer profiles
  - results/multi_model_<ts>/summary_table.csv        - peak layer per model
  - results/multi_model_<ts>/relative_depth_<task>.png - cross-model overlay

Usage:
    python notebooks\analyze_multi_model.py
    python notebooks\analyze_multi_model.py --task gsm8k
"""

import sys
import os
import json
import csv
import re
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from scipy import stats

from trajectory_metrics import consecutive_cosines
from hidden_state_capture import build_across_step_trajectory


PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


# Task configuration. Each task: how to identify runs, where to find step1 error.
TASKS = {
    "gsm8k": {
        "dir_pattern": "gsm8k_hard_",   # matches gsm8k_hard_run_* AND gsm8k_hard_<model>_run_*
        "error_strategy": "numeric",
    },
    "math": {
        "dir_pattern": "math_hard_",
        "error_strategy": "field",
        "error_field": "step1_error_magnitude",
    },
    "humaneval": {
        "dir_pattern": "humaneval_hard_",
        "error_strategy": "field",
        "error_field": "step1_error_magnitude",
    },
}


# Display ordering and colors for known models
MODEL_DISPLAY_ORDER = ["qwen2.5-7b", "llama-3-8b", "mistral-7b-v0.3", "gemma-2-9b"]
MODEL_COLORS = {
    "qwen2.5-7b": "#1f77b4",       # blue
    "llama-3-8b": "#ff7f0e",       # orange
    "mistral-7b-v0.3": "#2ca02c",  # green
    "gemma-2-9b": "#d62728",       # red
}
MODEL_LAYER_COUNTS = {
    "qwen2.5-7b": 28,
    "llama-3-8b": 32,
    "mistral-7b-v0.3": 32,
    "gemma-2-9b": 42,
}
# Qwen's empirical peak layer 15 out of 28 = 53.6% relative depth
QWEN_PEAK_LAYER = 15
QWEN_PEAK_FRAC = QWEN_PEAK_LAYER / 28.0


# ============================================================
# Helpers
# ============================================================

def model_short_from_name(model_name: str) -> str:
    """Derive a short slug from a HuggingFace model name."""
    short = model_name.split("/")[-1].lower()
    for suffix in ("-instruct", "-it", "-chat", "-meta"):
        short = short.replace(suffix, "")
    if short.startswith("meta-"):
        short = short[5:]
    return short


def extract_final_number(text: str):
    text_clean = re.sub(r'(\d),(\d)', r'\1\2', text)
    numbers = re.findall(r'-?\d+\.?\d*', text_clean)
    if not numbers:
        return None
    try:
        return float(numbers[-1])
    except ValueError:
        return None


def discover_runs_by_task_and_model() -> dict:
    """Walk DATA_DIR and group runs by (task, model_short).

    Returns: {task: {model_short: [run_dirs]}}
    """
    by_task_model = defaultdict(lambda: defaultdict(list))

    for run_dir in DATA_DIR.iterdir():
        if not run_dir.is_dir():
            continue
        if not (run_dir / "results.csv").exists():
            continue
        if not (run_dir / "metadata.json").exists():
            continue

        # Match task by prefix
        task_name = None
        for task, cfg in TASKS.items():
            if run_dir.name.startswith(cfg["dir_pattern"]):
                task_name = task
                break
        if task_name is None:
            continue

        try:
            with open(run_dir / "metadata.json") as f:
                meta = json.load(f)
        except Exception:
            continue

        if meta.get("n_problems", 0) < 30:
            continue

        # Determine model short name. Use explicit metadata field if present
        # (new runs), else derive from "model" field (legacy Qwen runs).
        model_short = meta.get("model_short")
        if not model_short:
            model_name = meta.get("model", "Qwen/Qwen2.5-7B-Instruct")
            model_short = model_short_from_name(model_name)

        by_task_model[task_name][model_short].append(run_dir)

    # Sort run_dirs by mtime within each group for reproducibility
    return {
        task: {
            model: sorted(runs, key=lambda p: p.stat().st_mtime)
            for model, runs in models.items()
        }
        for task, models in by_task_model.items()
    }


def load_problems_for_run(run_dir: Path, task: str) -> list:
    """Load problems from a run, returning list of dicts with step1_error and trajectory."""
    cfg = TASKS[task]
    with open(run_dir / "results.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    problems = []
    for row in rows:
        if row.get("error"):
            continue
        traj_path = run_dir / row["trajectory_file"]
        if not traj_path.exists():
            continue

        if cfg["error_strategy"] == "numeric":
            # GSM8K: compute relative error from ground_truth and step1 response
            try:
                ground_truth = float(row["ground_truth"])
            except (ValueError, KeyError):
                continue
            step1_val = extract_final_number(row.get("step1_response", ""))
            if step1_val is None:
                continue
            step1_err = abs(step1_val - ground_truth) / max(abs(ground_truth), 1.0)
        else:
            # MATH, HumanEval: read precomputed field
            raw = row.get(cfg["error_field"], "")
            if raw == "" or raw is None:
                continue
            try:
                step1_err = float(raw)
            except ValueError:
                continue

        if np.isnan(step1_err):
            continue

        data = np.load(traj_path)
        stack = data["within_pass_stack"].astype(np.float32)

        problems.append({
            "step1_rel_error": step1_err,
            "within_pass_stack": stack,
        })
    return problems


def rotation_s2_to_s3_at_layer(stack: np.ndarray, layer_idx: int) -> float:
    across_step = build_across_step_trajectory(stack, layer_idx)
    ccs = consecutive_cosines(across_step)
    return float(1.0 - ccs[1])


def compute_layer_profile(problems: list) -> dict:
    """For one (task, model) group: compute per-layer Spearman rho across problems.

    Returns dict with layers, rhos, ps, plus peak info.
    """
    if not problems:
        return None

    n_layers = problems[0]["within_pass_stack"].shape[1]
    errors = np.array([p["step1_rel_error"] for p in problems])

    rhos = np.full(n_layers, np.nan)
    ps = np.full(n_layers, np.nan)
    for layer in range(n_layers):
        rotations = np.array([
            rotation_s2_to_s3_at_layer(p["within_pass_stack"], layer)
            for p in problems
        ])
        try:
            rho, p = stats.spearmanr(rotations, errors)
            if not np.isnan(rho):
                rhos[layer] = float(rho)
                ps[layer] = float(p)
        except Exception:
            continue

    # Peak by absolute value
    valid = ~np.isnan(rhos)
    if not valid.any():
        return None

    peak_layer = int(np.argmax(np.where(valid, np.abs(rhos), -np.inf)))
    peak_rho = float(rhos[peak_layer])
    peak_p = float(ps[peak_layer])

    # Rho at Qwen's relative depth (54.6%). Match layer = round(QWEN_PEAK_FRAC * n_layers).
    qwen_depth_layer = int(round(QWEN_PEAK_FRAC * n_layers))
    qwen_depth_layer = min(qwen_depth_layer, n_layers - 1)
    rho_at_qwen_depth = float(rhos[qwen_depth_layer])
    p_at_qwen_depth = float(ps[qwen_depth_layer])

    return {
        "n_layers": n_layers,
        "n_problems": len(problems),
        "layers": list(range(n_layers)),
        "rhos": rhos.tolist(),
        "ps": ps.tolist(),
        "peak_layer": peak_layer,
        "peak_rho": peak_rho,
        "peak_p": peak_p,
        "peak_depth_frac": peak_layer / n_layers,
        "qwen_depth_layer": qwen_depth_layer,
        "rho_at_qwen_depth": rho_at_qwen_depth,
        "p_at_qwen_depth": p_at_qwen_depth,
    }


def model_sort_key(model_short: str) -> int:
    """Sort known models in the canonical order; others go to the end alphabetically."""
    if model_short in MODEL_DISPLAY_ORDER:
        return MODEL_DISPLAY_ORDER.index(model_short)
    return 1000  # unknown models sorted at end


# ============================================================
# Plotting
# ============================================================

def plot_relative_depth_comparison(task: str, per_model: dict, out_dir: Path):
    """One panel: each model's layer profile plotted vs relative depth (0-1).

    Vertical band marks Qwen's empirical peak depth (54.6%).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(11, 6))

    models_sorted = sorted(per_model.keys(), key=model_sort_key)
    for model in models_sorted:
        profile = per_model[model]
        if profile is None:
            continue
        depth_fracs = [layer / profile["n_layers"] for layer in profile["layers"]]
        color = MODEL_COLORS.get(model, "#777777")
        ax.plot(
            depth_fracs,
            profile["rhos"],
            marker="o",
            markersize=4,
            linewidth=2,
            color=color,
            label=f"{model} (n={profile['n_problems']}, {profile['n_layers']}L)",
        )

    # Reference: Qwen empirical peak band 13-16 of 28 = roughly 46-57% depth
    ax.axvspan(13/28, 16/28, alpha=0.12, color="orange", label="Qwen empirical peak band (L13-L16)")
    ax.axvline(QWEN_PEAK_FRAC, linestyle="--", color="gray", linewidth=1, alpha=0.5,
               label=f"Qwen peak ({QWEN_PEAK_FRAC:.0%} depth)")
    ax.axhline(0, color="black", linewidth=0.5)

    # Approximate p<0.05 threshold for n=150 (Spearman)
    ax.axhline(0.16, color="red", linestyle=":", linewidth=0.5, alpha=0.5,
               label="p=0.05 threshold (n=150)")
    ax.axhline(-0.16, color="red", linestyle=":", linewidth=0.5, alpha=0.5)

    ax.set_xlabel("Relative depth (layer_idx / n_layers)")
    ax.set_ylabel("Spearman rho (rotation_s2_to_s3 vs step1 error)")
    ax.set_title(f"{task.upper()}: Cross-model layer profile, normalized by depth")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    plot_path = out_dir / f"relative_depth_{task}.png"
    plt.savefig(plot_path, dpi=120)
    plt.close()
    return plot_path


def plot_absolute_layer_comparison(task: str, per_model: dict, out_dir: Path):
    """Same data but X-axis is absolute layer index. Useful when models have similar depths."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(11, 6))
    models_sorted = sorted(per_model.keys(), key=model_sort_key)
    for model in models_sorted:
        profile = per_model[model]
        if profile is None:
            continue
        color = MODEL_COLORS.get(model, "#777777")
        ax.plot(
            profile["layers"],
            profile["rhos"],
            marker="o",
            markersize=4,
            linewidth=2,
            color=color,
            label=f"{model} (n={profile['n_problems']}, {profile['n_layers']}L)",
        )

    ax.axvspan(13, 16, alpha=0.12, color="orange", label="Qwen empirical peak band (L13-L16)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(0.16, color="red", linestyle=":", linewidth=0.5, alpha=0.5,
               label="p=0.05 threshold (n=150)")
    ax.axhline(-0.16, color="red", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Layer index (absolute)")
    ax.set_ylabel("Spearman rho (rotation_s2_to_s3 vs step1 error)")
    ax.set_title(f"{task.upper()}: Cross-model layer profile, absolute layer index")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    plot_path = out_dir / f"absolute_layer_{task}.png"
    plt.savefig(plot_path, dpi=120)
    plt.close()
    return plot_path


# ============================================================
# Main analysis
# ============================================================

def analyze_task_per_model(task: str, runs_per_model: dict, out_dir: Path) -> dict:
    """For one task, compute layer profiles per model and write artifacts.

    Returns: {model_short: profile_dict}
    """
    print()
    print("=" * 78)
    print(f"TASK: {task.upper()}")
    print("=" * 78)

    if not runs_per_model:
        print(f"  No runs found for {task}.")
        return {}

    per_model = {}
    for model_short, run_dirs in sorted(runs_per_model.items(), key=lambda kv: model_sort_key(kv[0])):
        print(f"\n  Model: {model_short}")
        print(f"    Found {len(run_dirs)} runs:")
        all_problems = []
        for r in run_dirs:
            problems = load_problems_for_run(r, task)
            print(f"      {r.name}: {len(problems)} problems")
            all_problems.extend(problems)
        if not all_problems:
            print(f"    No usable problems.")
            per_model[model_short] = None
            continue
        print(f"    Total pooled: {len(all_problems)}")

        profile = compute_layer_profile(all_problems)
        if profile is None:
            print(f"    Failed to compute profile.")
            per_model[model_short] = None
            continue

        print(f"    n_layers={profile['n_layers']}, peak layer={profile['peak_layer']} "
              f"(depth {profile['peak_depth_frac']:.0%}), "
              f"peak rho={profile['peak_rho']:+.3f} p={profile['peak_p']:.4f}")
        print(f"    Rho at Qwen-equivalent depth (L{profile['qwen_depth_layer']}): "
              f"{profile['rho_at_qwen_depth']:+.3f} p={profile['p_at_qwen_depth']:.4f}")

        per_model[model_short] = profile

    # Plots
    if any(v is not None for v in per_model.values()):
        rd_path = plot_relative_depth_comparison(task, per_model, out_dir)
        al_path = plot_absolute_layer_comparison(task, per_model, out_dir)
        if rd_path:
            print(f"\n  Relative-depth plot: {rd_path}")
        if al_path:
            print(f"  Absolute-layer plot: {al_path}")

    return per_model


def write_summary_csv(all_results: dict, out_dir: Path):
    """Write a summary table of (task, model) -> peak info."""
    rows = []
    for task, per_model in all_results.items():
        for model, profile in per_model.items():
            if profile is None:
                rows.append({
                    "task": task,
                    "model": model,
                    "n_layers": MODEL_LAYER_COUNTS.get(model, ""),
                    "n_problems": 0,
                    "peak_layer": "",
                    "peak_depth_frac": "",
                    "peak_rho": "",
                    "peak_p": "",
                    "rho_at_qwen_depth": "",
                    "p_at_qwen_depth": "",
                })
                continue
            rows.append({
                "task": task,
                "model": model,
                "n_layers": profile["n_layers"],
                "n_problems": profile["n_problems"],
                "peak_layer": profile["peak_layer"],
                "peak_depth_frac": f"{profile['peak_depth_frac']:.3f}",
                "peak_rho": f"{profile['peak_rho']:+.3f}",
                "peak_p": f"{profile['peak_p']:.4f}",
                "rho_at_qwen_depth": f"{profile['rho_at_qwen_depth']:+.3f}",
                "p_at_qwen_depth": f"{profile['p_at_qwen_depth']:.4f}",
            })

    if not rows:
        return None

    csv_path = out_dir / "summary_table.csv"
    fieldnames = ["task", "model", "n_layers", "n_problems",
                  "peak_layer", "peak_depth_frac", "peak_rho", "peak_p",
                  "rho_at_qwen_depth", "p_at_qwen_depth"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def write_per_model_profiles_csv(all_results: dict, out_dir: Path):
    """Long-format CSV: one row per (task, model, layer)."""
    csv_path = out_dir / "per_model_profiles.csv"
    fieldnames = ["task", "model", "n_layers", "layer", "depth_frac", "rho", "p"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for task, per_model in all_results.items():
            for model, profile in per_model.items():
                if profile is None:
                    continue
                for layer, rho, p in zip(profile["layers"], profile["rhos"], profile["ps"]):
                    writer.writerow({
                        "task": task,
                        "model": model,
                        "n_layers": profile["n_layers"],
                        "layer": layer,
                        "depth_frac": f"{layer / profile['n_layers']:.4f}",
                        "rho": f"{rho:+.4f}" if not np.isnan(rho) else "",
                        "p": f"{p:.4f}" if not np.isnan(p) else "",
                    })
    return csv_path


def print_cross_model_summary(all_results: dict):
    """Pretty-print the cross-model comparison."""
    print()
    print("=" * 78)
    print("CROSS-MODEL SUMMARY")
    print("=" * 78)
    print(f"  {'task':<10} {'model':<18} {'n':>4} {'L_peak':>7} {'depth':>6} "
          f"{'rho_pk':>8} {'p_pk':>9} {'rho@qwn':>8} {'p@qwn':>9}")

    for task, per_model in all_results.items():
        for model in sorted(per_model.keys(), key=model_sort_key):
            profile = per_model[model]
            if profile is None:
                print(f"  {task:<10} {model:<18} {'-':>4}")
                continue
            print(f"  {task:<10} {model:<18} {profile['n_problems']:>4} "
                  f"{profile['peak_layer']:>7} "
                  f"{profile['peak_depth_frac']:>6.2f} "
                  f"{profile['peak_rho']:>+8.3f} "
                  f"{profile['peak_p']:>9.4f} "
                  f"{profile['rho_at_qwen_depth']:>+8.3f} "
                  f"{profile['p_at_qwen_depth']:>9.4f}")

    print()
    print("Interpretation:")
    print("  - 'depth' is peak_layer / n_layers. If similar across models for a task,")
    print("    the trajectory geometry phenomenon localizes to the same relative depth.")
    print("  - 'rho@qwn' is Spearman rho at the depth equivalent to Qwen's L15 (54.6%).")
    print("    If positive and significant across models, the GSM8K finding replicates.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all",
                        choices=["all"] + list(TASKS.keys()))
    args = parser.parse_args()

    tasks_to_run = list(TASKS.keys()) if args.task == "all" else [args.task]

    print("Discovering runs...")
    by_task_model = discover_runs_by_task_and_model()
    if not by_task_model:
        print(f"No runs found in {DATA_DIR}")
        return

    print(f"Found runs for tasks: {sorted(by_task_model.keys())}")
    for task, models in sorted(by_task_model.items()):
        print(f"  {task}:")
        for model, runs in sorted(models.items(), key=lambda kv: model_sort_key(kv[0])):
            print(f"    {model}: {len(runs)} runs")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_DIR / f"multi_model_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for task in tasks_to_run:
        if task not in by_task_model:
            print(f"\nSkipping {task}: no data.")
            continue
        all_results[task] = analyze_task_per_model(task, by_task_model[task], out_dir)

    summary_path = write_summary_csv(all_results, out_dir)
    profiles_path = write_per_model_profiles_csv(all_results, out_dir)
    print_cross_model_summary(all_results)

    print()
    print(f"Outputs in: {out_dir}")
    if summary_path:
        print(f"  summary_table.csv          - peak per (task, model)")
    if profiles_path:
        print(f"  per_model_profiles.csv     - full layer profiles, long format")
    print(f"  relative_depth_<task>.png  - cross-model overlay normalized by depth")
    print(f"  absolute_layer_<task>.png  - cross-model overlay, absolute layer index")


if __name__ == "__main__":
    main()
