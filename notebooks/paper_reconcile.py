"""
Paper reconciliation script.

Prints, in ONE block, everything the methods paper needs:
  1. Run inventory per (task, model) - which runs, how many problems each
  2. Category distributions per (task, model)
  3. The rotation metric definition and strata logic actually used
  4. The subset-correlation table at the paper's headline layers

Run from the project root:
    python notebooks\\paper_reconcile.py

Then paste the ENTIRE output back. No files needed beyond this.
"""

import sys, os, csv, json, re
from pathlib import Path
from collections import defaultdict, Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "src"
NB_DIR = PROJECT_ROOT / "notebooks"

TASK_PREFIXES = {"gsm8k": "gsm8k_hard", "math": "math_hard", "humaneval": "humaneval_hard"}

# Layers the paper reports at, per (task, model). None = let script pick peak.
HEADLINE_LAYERS = {
    ("gsm8k", "qwen2.5-7b"): 15,
    ("gsm8k", "llama-3-8b"): 0,
    ("gsm8k", "mistral-7b-v0.3"): None,
    ("gsm8k", "gemma-2-9b"): None,
    ("math", "qwen2.5-7b"): 25,
    ("math", "llama-3-8b"): None,
    ("math", "gemma-2-9b"): None,
    ("humaneval", "qwen2.5-7b"): None,
    ("humaneval", "llama-3-8b"): None,
    ("humaneval", "gemma-2-9b"): None,
}

MIN_PROBLEMS = 20   # exclude smoke runs


def banner(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


# ---------------------------------------------------------------- environment
def section_environment():
    banner("1. ENVIRONMENT")
    import platform
    print(f"  python      : {platform.python_version()}")
    for mod in ("torch", "transformers", "numpy", "scipy"):
        try:
            m = __import__(mod)
            print(f"  {mod:<12}: {getattr(m, '__version__', '?')}")
        except Exception as e:
            print(f"  {mod:<12}: NOT FOUND ({e})")
    print(f"  project root: {PROJECT_ROOT}")


# ----------------------------------------------------------------- code dump
def section_code():
    banner("2. KEY CODE DEFINITIONS (verbatim)")
    # rotation metric: from the subset-check script
    targets = [
        (NB_DIR / "humaneval_subset_check.py",
         ["rotation_s2_to_s3_at_layer", "step1_rel_error_numeric",
          "step1_error_humaneval", "spearman_safe"]),
        (SRC_DIR / "trajectory_metrics.py",
         ["consecutive_cosines", "displacements"]),
    ]
    for path, funcs in targets:
        if not path.exists():
            print(f"\n  [MISSING] {path}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for fn in funcs:
            start = None
            for i, line in enumerate(text):
                if line.strip().startswith(f"def {fn}"):
                    start = i
                    break
            if start is None:
                print(f"\n  [{path.name}] def {fn}: NOT FOUND")
                continue
            # capture until next top-level def/class or EOF
            end = len(text)
            for j in range(start + 1, len(text)):
                s = text[j]
                if s and not s[0].isspace() and (s.startswith("def ") or s.startswith("class ")):
                    end = j
                    break
            print(f"\n  --- {path.name} :: {fn} ---")
            for line in text[start:end]:
                print("  " + line)


# ------------------------------------------------------------ run discovery
def discover_runs(task):
    prefix = TASK_PREFIXES[task]
    runs = defaultdict(list)
    if not DATA_DIR.exists():
        return runs
    for d in sorted(DATA_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith(prefix + "_"):
            continue
        rest = d.name[len(prefix) + 1:]
        model = "qwen2.5-7b" if rest.startswith("run_") else rest.split("_run_")[0]
        meta = d / "metadata.json"
        if meta.exists():
            try:
                model = json.loads(meta.read_text()).get("model_short", model)
            except Exception:
                pass
        runs[model].append(d)
    return runs


def load_rows(run_dir):
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_traj(run_dir, row):
    rel = row.get("trajectory_file")
    if not rel:
        return None
    p = run_dir / rel
    if not p.exists():
        return None
    try:
        with np.load(p) as npz:
            stack = npz["within_pass_stack"]
        if stack.ndim == 3 and stack.shape[0] == 3:
            return stack
    except Exception:
        return None
    return None


# ----------------------------------------------------------- run inventory
def section_inventory():
    banner("3. RUN INVENTORY  (runs >= %d problems only)" % MIN_PROBLEMS)
    for task in ("gsm8k", "math", "humaneval"):
        runs = discover_runs(task)
        print(f"\n  TASK: {task}")
        for model in sorted(runs):
            kept, dropped = [], []
            for d in runs[model]:
                n = len(load_rows(d))
                (kept if n >= MIN_PROBLEMS else dropped).append((d.name, n))
            total = sum(n for _, n in kept)
            print(f"    {model:<16} kept {len(kept)} runs, pooled n={total}")
            for name, n in kept:
                print(f"        {name}  ({n})")
            for name, n in dropped:
                print(f"        [excluded smoke run] {name}  ({n})")


# ----------------------------------------------------- category distribution
def section_categories():
    banner("4. CATEGORY DISTRIBUTION  (pooled, runs >= %d)" % MIN_PROBLEMS)
    for task in ("gsm8k", "math", "humaneval"):
        runs = discover_runs(task)
        print(f"\n  TASK: {task}")
        for model in sorted(runs):
            cats = Counter()
            for d in runs[model]:
                rows = load_rows(d)
                if len(rows) < MIN_PROBLEMS:
                    continue
                for r in rows:
                    if r.get("error"):
                        continue
                    cats[r.get("category", "unknown")] += 1
            tot = sum(cats.values())
            if tot == 0:
                continue
            parts = "  ".join(
                f"{c}={cats.get(c,0)}"
                for c in ("stable_correct", "recovered", "degraded", "stable_wrong", "unknown")
                if cats.get(c, 0)
            )
            active = cats.get("recovered", 0) + cats.get("degraded", 0)
            stable = cats.get("stable_correct", 0) + cats.get("stable_wrong", 0)
            print(f"    {model:<16} n={tot}  |  {parts}")
            print(f"    {'':<16}        refinement-active={active}  stable={stable}")


# ------------------------------------------------------------ rotation metric
def rotation_at(stack, layer, eps=1e-8):
    s1 = stack[0, layer, :].astype(np.float64)
    s2 = stack[1, layer, :].astype(np.float64)
    s3 = stack[2, layer, :].astype(np.float64)
    d1, d2 = s2 - s1, s3 - s2
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    if n1 < eps or n2 < eps:
        return np.nan
    cos = np.clip(np.dot(d1, d2) / (n1 * n2), -1.0, 1.0)
    return float(np.arccos(cos))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def step1_error(row, task):
    if task == "humaneval":
        for k in ("step1_pass_frac", "step1_passrate", "step1_frac"):
            v = _f(row.get(k))
            if v is not None:
                return 1.0 - v
        sc = row.get("step1_correct")
        if sc in ("True", "true", "1", True):
            return 0.0
        if sc in ("False", "false", "0", False):
            return 1.0
        return None
    truth = _f(row.get("ground_truth"))
    s1 = _f(row.get("step1_extracted"))
    if truth is None or s1 is None:
        return None
    return abs(s1 - truth) / max(abs(truth), 1.0)


def spearman_safe(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 8 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan, np.nan, n
    rho, p = stats.spearmanr(x, y)
    return float(rho), float(p), n


# --------------------------------------------------- subset-correlation table
def section_subset_table():
    banner("5. SUBSET-CORRELATION TABLE  (the paper's core result)")
    print("  For each (task, model): rotation_s2_to_s3 vs step-1 error,")
    print("  computed on ALL problems / refinement-active / stable, at the")
    print("  headline layer. 'auto' = layer of max |rho| over all problems.\n")
    header = (f"  {'task':<10} {'model':<16} {'layer':>6} {'subset':<20}"
              f" {'rho':>9} {'p':>10} {'n':>6}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for task in ("gsm8k", "math", "humaneval"):
        runs = discover_runs(task)
        for model in sorted(runs):
            records = []
            n_layers = None
            for d in runs[model]:
                rows = load_rows(d)
                if len(rows) < MIN_PROBLEMS:
                    continue
                for r in rows:
                    if r.get("error"):
                        continue
                    stack = load_traj(d, r)
                    if stack is None:
                        continue
                    if n_layers is None:
                        n_layers = stack.shape[1]
                    err = step1_error(r, task)
                    if err is None:
                        continue
                    records.append((stack, err, r.get("category", "unknown")))
            if not records or n_layers is None:
                print(f"  {task:<10} {model:<16}  no usable problems")
                continue

            errs = np.array([r[1] for r in records])
            cats = np.array([r[2] for r in records])

            fixed = HEADLINE_LAYERS.get((task, model))
            if fixed is None:
                best_L, best_abs = 0, -1.0
                for L in range(n_layers):
                    rot = np.array([rotation_at(r[0], L) for r in records])
                    rho, p, n = spearman_safe(rot, errs)
                    if np.isfinite(rho) and abs(rho) > best_abs:
                        best_abs, best_L = abs(rho), L
                layer = best_L
                layer_label = f"{layer}(auto)"
            else:
                layer = min(fixed, n_layers - 1)
                layer_label = str(layer)

            rot = np.array([rotation_at(r[0], layer) for r in records])
            active = np.isin(cats, ["recovered", "degraded"])
            stable = np.isin(cats, ["stable_correct", "stable_wrong"])

            for label, mask in (("all problems", np.ones(len(records), bool)),
                                ("refinement-active", active),
                                ("stable", stable)):
                rho, p, n = spearman_safe(rot[mask], errs[mask])
                rs = "  n/a" if not np.isfinite(rho) else f"{rho:+.3f}"
                ps = "    n/a" if not np.isfinite(p) else f"{p:.4f}"
                star = "*" if (np.isfinite(p) and p < 0.05) else " "
                print(f"  {task:<10} {model:<16} {layer_label:>6} {label:<20}"
                      f" {rs:>9} {ps:>9}{star} {n:>6}")
            print()


if __name__ == "__main__":
    print("#" * 72)
    print("# PAPER RECONCILIATION DUMP  -- paste this entire output back")
    print("#" * 72)
    section_environment()
    section_code()
    section_inventory()
    section_categories()
    section_subset_table()
    print("\n" + "#" * 72)
    print("# END OF DUMP")
    print("#" * 72)
