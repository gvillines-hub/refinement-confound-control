# refinement-confound-control

A confound control for trajectory-geometry studies of LLM self-refinement.

## What this is

When a hidden-state trajectory metric (rotation, curvature, displacement) is
correlated against a model's error signal over a pooled set of problems, the
resulting coefficient mixes two different effects:

- a **refinement effect** — geometry that reflects the model actually revising
  its answer, and
- a **correctness effect** — geometry that merely differs between problems the
  model gets right and problems it gets wrong, independent of any revision.

The correctness effect is well established (the SAPLMA line of work and its
successors). It is **not** what a study of self-refinement intends to measure,
but a pooled correlation cannot tell the two apart.

This repository contains:

1. A small **confound-control diagnostic** that separates the two effects by
   stratifying problems into a *refinement-active* set (the answer changed
   between the first and final response) and a *stable* set (it did not), then
   recomputing the correlation within each stratum. A genuine refinement signal
   must appear in the refinement-active stratum.
2. The **instrumentation and experiment code** that produced the dataset the
   control was developed and validated on: a three-step self-refinement
   protocol run across four model families (Qwen2.5-7B, Llama-3-8B,
   Mistral-7B-v0.3, Gemma-2-9B) and three task types (GSM8K, MATH, HumanEval).
3. The **methods paper** describing the control, its motivation, and the
   negative result it produced (`paper/refinement_confound_control.md`).

## The result, in one paragraph

Applied across all four models and three tasks, the control returns a uniform
negative result: every pooled rotation–error correlation either vanishes or is
shown to be carried entirely by the *stable* stratum once the control is
applied. No refinement-specific geometric signal survives. The contribution of
this work is therefore not a signal — it is the control that established the
signal's absence, including the retraction of an earlier finding of our own
that had looked statistically clean. See the paper for the full account.

## Repository layout

```
src/                       architecture-agnostic instrumentation
  model_utils.py             model loading across Qwen/Llama/Mistral/Gemma
  hidden_state_capture.py    forward-hook hidden-state capture
  trajectory_metrics.py      geometry primitives (displacement, cosine, ...)
notebooks/                 experiment and analysis scripts
  run_gsm8k_hard.py          self-refinement run, GSM8K
  run_math_hard.py           self-refinement run, MATH
  run_humaneval_hard.py      self-refinement run, HumanEval
  analyze_multi_model.py     cross-model layer-profile analyzer
  humaneval_subset_check.py  THE CONTROL: subset-correlation diagnostic
  paper_reconcile.py         reproduces every number in the paper
paper/
  refinement_confound_control.md   the methods paper
LICENSE                    Apache 2.0
```

## Important: data is not shipped

The raw hidden-state trajectory tensors (`data/`) and analysis outputs
(`results/`) are **not** included in this repository. The trajectory dataset is
multiple gigabytes of `.npz` files and is regenerable from the run scripts.

This means: cloning the repo gives you the code, but the analysis scripts
(`humaneval_subset_check.py`, `paper_reconcile.py`) read from a `data/`
directory that **you must generate first** by running the experiment scripts.
Running an analyzer on a fresh clone with no `data/` directory will produce no
output — that is expected, not a bug.

## Reproducing the experiment

Requirements: Python 3.12, a CUDA GPU with ~8 GB free (the runs use 4-bit NF4
quantization), and a Hugging Face account with access granted to the gated
models. Tested with `torch 2.9`, `transformers 4.57`, `numpy 1.26`,
`scipy 1.16`.

```
pip install torch transformers bitsandbytes datasets numpy scipy

# one (task, model, seed) run -> writes a run directory under data/
python notebooks/run_gsm8k_hard.py --n_problems 50 --seed 42 --model_name Qwen/Qwen2.5-7B-Instruct

# repeat for the seeds, tasks, and models you want to cover, then:
python notebooks/analyze_multi_model.py        # cross-model layer profiles
python notebooks/humaneval_subset_check.py     # the confound control
python notebooks/paper_reconcile.py            # every number in the paper
```

## Using the control on your own work

The control itself (`humaneval_subset_check.py`) is the reusable piece. It
expects, per problem: a hidden-state trajectory, a continuous error signal, and
a category label indicating whether the answer changed between the first and
final response. If your own self-refinement or trajectory-geometry experiment
produces those three things, the same three-stratum recomputation applies. The
script is documented inline; the paper's Section 5 states the interpretation
rule.

## Citing

If you use the control or build on this work, please cite the methods paper
(`paper/refinement_confound_control.md`).

## License

Apache License 2.0. See `LICENSE`.
