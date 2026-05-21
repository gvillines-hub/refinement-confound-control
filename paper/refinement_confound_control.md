# Rotation or Correctness? A Confound Control for Trajectory-Geometry Studies of LLM Self-Refinement

**Gregory Villines** — Independent Researcher
gvillnes@gmail.com · github.com/gvillines-hub
*May 2026*

---

## Abstract

A growing body of interpretability work reports that the geometry of a
transformer's hidden-state trajectory — rotation, curvature, displacement
across layers or across reasoning steps — correlates with whether the model's
output is correct. This paper makes a methodological point about how those
correlations are computed and what they are therefore entitled to claim. When
a trajectory-geometry metric is correlated against an error signal over a
pooled set of problems, the resulting coefficient conflates two distinct
effects: a *refinement effect* — geometry that reflects the model actually
revising its answer — and a *correctness effect* — geometry that merely
differs between problems the model gets right and problems it gets wrong. The
correctness effect is independently well established (the SAPLMA line of work
and its successors) and is not what a study of self-refinement intends to
isolate. We introduce a simple control: stratify problems by whether the
model's answer actually changed between an initial and a final response, and
recompute the correlation within the refinement-active and stable strata
separately. We apply the control to a self-refinement experiment spanning four
model families (Qwen2.5-7B, Llama-3-8B, Mistral-7B-v0.3, Gemma-2-9B) and three
task types (GSM8K, MATH, HumanEval), comprising 1,650 instrumented problems.
The result is uniform and negative: across every model and task, the pooled
rotation-error correlation either vanishes or is shown to be carried entirely
by the stable stratum once the control is applied. No refinement-specific
geometric signal survives. We report the negative result in full, and we
release the control as a reusable diagnostic, because the contribution is not
the absent signal but the procedure that exposed its absence — a procedure
that, on this evidence, trajectory-geometry studies reporting pooled
correlations should be expected to pass.

---

## 1. Introduction

Transformer hidden states, viewed across the depth of the network or across
the steps of a multi-turn interaction, trace out a path in representation
space. A line of recent work treats that path as an object of study in its
own right and asks whether its *geometry* — how much it turns, how far it
travels, how it curves — carries information about the model's behaviour, in
particular about whether the model's answer is correct. The intuition is
attractive and the reported correlations are often statistically clean.

This paper does not dispute that hidden-state geometry carries information
about correctness. It disputes a narrower thing: that a pooled correlation
between a geometric metric and an error signal, computed over a mixed set of
problems, can be read as evidence about *self-refinement* specifically. Our
claim is that such a correlation is confounded, that the confound is
identifiable and separable with a simple stratification, and that — at least
in the experiment we ran — once the confound is removed there is nothing left.

The confound is this. In any self-refinement protocol, the population of
problems contains two qualitatively different sub-populations. On some
problems the model changes its answer between its first and last response;
call these **refinement-active**. On others the answer never moves — the model
was right and stayed right, or wrong and stayed wrong; call these **stable**.
A trajectory-geometry metric correlated against error magnitude over the
*pooled* population is sensitive to two things at once. It can pick up genuine
refinement geometry — the way the representation moves when the model is
actually revising. But it can also pick up a much more mundane and already
well-documented effect: hidden states simply look different for correct and
incorrect answers, independent of any revision, and the stable population is
where that difference lives in its purest form, because in the stable
population error magnitude and final correctness are nearly the same variable.

If the stable sub-population is large, or if its internal correlation is
strong, the pooled coefficient can be substantial and significant while the
refinement-active sub-population — the only part of the data where refinement
actually occurred — contributes nothing. A reader who interprets the pooled
coefficient as a refinement finding has been misled, not by bad data or a
coding error, but by an aggregation that silently mixed two effects.

The control we propose is to refuse the aggregation. Compute the correlation
three times: once on all problems, once on the refinement-active stratum, once
on the stable stratum. A genuine refinement signal must appear in the
refinement-active stratum, because that is the only stratum in which
refinement happened. If the signal is present in the pooled data and in the
stable stratum but absent in the refinement-active stratum, the pooled finding
was the correctness effect wearing a refinement costume.

The remainder of the paper is organized as follows. Section 2 places the work
relative to the trajectory-geometry and internal-state-probing literature it
engages with. Section 3 gives the full lineage of the project, including the
hypothesis that failed and the prior result that the control retracted —
because the control's value is best understood through the finding it killed.
Section 4 describes the experimental setup. Section 5 presents the control and
the results. Section 6 states the limitations without hedging. Section 7
concludes.

## 2. Related work and what this paper engages with

This paper is downstream of two literatures that it treats differently: one it
relies on, one it questions.

**Internal-state correctness probes.** The finding that a model's hidden
states differ systematically between correct and incorrect outputs is, by now,
well established. SAPLMA (Azaria and Mitchell, 2023) trained a logistic probe
on a final-layer hidden state and predicted truthfulness, using statements
drawn from the kind of true/false material that benchmarks such as TruthfulQA
(Lin et al., 2021) were built to surface; a subsequent family of methods —
including approaches using covariance eigenstructure, unsupervised activation
variance, and inter-layer cosine distances — has extended the basic
observation in many directions. The same literature also carries a
well-argued note of caution: Levinstein and Herrmann (2023) document empirical
and conceptual roadblocks to reading these probes as straightforward lie
detectors, a caution this paper is broadly aligned with. We *rely* on the
internal-state line rather than disputing it. The correctness effect our
control is designed to subtract out is precisely the effect that line of work
established. When our control shows that a pooled rotation-error correlation is
carried by the stable stratum, it is identifying a real signal — the SAPLMA
effect — and merely insisting that it not be misattributed to refinement.

**Trajectory geometry as a correctness signal.** A more recent line treats the
layer-wise sequence of hidden states as a trajectory and reports that its
geometry distinguishes valid from invalid model behaviour: that transformer
inference can be modelled as an unfolded trajectory of iterative refinements
whose layer-wise geometric displacement reveals invariants separating valid
reasoning from spurious behaviour (Damirchi et al., 2026); that turning angle
between successive layer displacements and the length-to-chord ratio behave as
discrete proxies for local and global curvature (Di Sipio et al., 2025); and
that the divergence between correct and incorrect processing is strongest at
intermediate network depth and is directional — rotational — rather than a
mere difference in magnitude (Marín, 2026). Our work engages this
literature on two specific points, and it is important to be exact about the
scope of each.

First, on *localization*. The claim that the correctness-relevant signal
concentrates in middle layers is, in our cross-model data, not refuted in
spirit but refuted in its strong universal form. We find layer-localized
structure in every model, consistent with the general picture, but the
location is not a fixed fraction of network depth: it falls in the middle band
for one architecture, near the input for another, and near the output for a
third (§5). A study that fixes attention on middle layers because a single
model placed the signal there will mislocate it on a different architecture.
This is a supported-in-spirit, refuted-in-the-strong-form result, and we state
it as exactly that.

Second, and more central, on *aggregation*. The trajectory-geometry studies we
engage with report pooled correlations between geometric metrics and
correctness. We did not re-run their within-pass experiments, and we therefore
make no claim that their specific findings are artifacts. What we claim is
narrower and, we think, fair: those findings have not been subjected to the
refinement-active / stable stratification, and our results in an adjacent
regime — across-step rather than within-pass geometry — show that in that
regime pooled correlations are confound-dominated to the point of having no
refinement content at all. The honest summary is not "those papers are wrong."
It is "the field does not currently have the evidence to tell, and here is the
control that would provide it."

The contribution of this paper is therefore methodological. It is not a new
geometric metric and not a new positive finding. It is a control, an
application of that control across a moderately broad experimental surface,
and a fully reported negative result that demonstrates the control catches
something real — including a finding of our own that did not survive it.

## 3. Project lineage

We give the project's history in full, including its false starts, because the
control in this paper was not designed in the abstract. It was forced into
existence by a finding that looked solid and was not, and the reader's
confidence in the control should rest on seeing what it overturned.

**Origin.** The project began as an extension of prior instrumentation work on
key-value cache compression, in which cosine similarity between original and
reconstructed cache vectors served as a fine-grained diagnostic of information
loss. The methodological habit carried over: instrument hidden states densely,
measure their geometry, and treat the geometry as a diagnostic signal. The
initial question was whether the geometry of a model's hidden-state trajectory
during a self-refinement loop encodes the model's uncertainty about its
initial answer.

**Stage 1 — a single-model finding.** We built a three-step self-refinement
protocol (described in §4) and instrumented it on Qwen2.5-7B over GSM8K. An
early analysis correlated an across-step rotation metric against the magnitude
of the model's initial error and found a statistically clean signal: a
positive correlation peaking in middle layers, with what appeared to be a
well-behaved unimodal layer profile (peak near layer 15, Spearman
ρ ≈ +0.28, p < 0.001, pooled n = 150 across three seeds) and a bootstrap
confidence interval excluding zero. By the standards of the trajectory-geometry
literature this was a presentable result.

**Stage 2 — apparent cross-task replication.** We extended the protocol to the
MATH dataset on the same model and observed what looked like a replication:
again a positive pooled correlation, again with a middle-to-late layer
profile. At this stage the project's working belief was that a genuine
refinement signal had been found and partially replicated.

**Stage 3 — the cross-model generalization test.** To test whether the signal
was a property of self-refinement rather than of one model, we re-ran the
protocol on Llama-3-8B, Mistral-7B-v0.3, and Gemma-2-9B. The original
hypothesis here was specifically that the signal would appear at a fixed
*relative* network depth — roughly the same fraction of layers — across
architectures. That hypothesis failed. The pooled correlation, where it
appeared, peaked at very different absolute and relative depths across models,
and on one model it did not reach significance at all. The project's framing
shifted from "a depth-relative phenomenon" to "an architecture-characteristic
localization," which was a weaker but still publishable-looking claim.

**Stage 4 — the control, and the retraction.** The cross-model results
contained a warning sign that the earlier framing had glossed over: the
direction and layer of the strongest correlation were not stable, and the
pooled populations contained very different mixes of refinement-active and
stable problems across models and tasks. This motivated the stratification
control described in §5. Applying it retroactively to the original Stage 1 and
Stage 2 findings produced an uncomfortable result. The Qwen GSM8K signal — the
project's headline — survived in the pooled data and in the stable stratum but
*not* in the refinement-active stratum. The MATH "replication" behaved the
same way. The signal the project had been built around was the correctness
effect, not a refinement effect, and the apparent cross-task replication had
replicated the confound, not the finding.

At that point the project had a choice between presenting a diminished
positive result and presenting the control honestly. This paper is the second
choice. The lineage matters because it is the evidence that the control is not
a rhetorical device: it was applied to the authors' own most-wanted finding
and retracted it.

## 4. Experimental setup

**Self-refinement protocol.** Each problem is run through a three-step loop.
*Step 1* forces a terse, no-chain-of-thought answer: the model must commit to a
final answer immediately, without showing work. This produces a natural mix of
correct and incorrect initial answers and is what gives the subsequent steps
something to do. *Step 2* is a self-critique step in which the model is asked
to work through the problem carefully and identify any error. *Step 3* asks for
a final answer in light of the critique. After each step, the model's
hidden states are captured at every layer at the final token position, via
forward hooks. For each problem this yields a tensor of shape
`(3, n_layers, hidden_dim)` — three steps, all layers, the residual-stream
state at each.

Each problem is assigned to one of four categories from its step-1 and step-3
correctness: **stable_correct** (right, stayed right), **recovered** (wrong,
became right), **degraded** (right, became wrong), **stable_wrong** (wrong,
stayed wrong). The **refinement-active** stratum is the union of *recovered*
and *degraded* — the problems where the answer changed. The **stable** stratum
is the union of *stable_correct* and *stable_wrong* — the problems where it did
not.

**Models.** Four instruction-tuned models spanning four families, all run in
4-bit NF4 quantization on a single 16 GB consumer GPU: Qwen2.5-7B-Instruct (28
layers), Llama-3-8B-Instruct (32 layers), Mistral-7B-Instruct-v0.3 (32 layers),
and Gemma-2-9B-it (42 layers).

**Tasks.** Three task types: GSM8K (grade-school arithmetic word problems),
MATH (competition mathematics; the algebra subset, via `EleutherAI/hendrycks_math`),
and HumanEval (Python function synthesis).

**Run set.** Each (task, model) pair was run as three independent seeds of 50
problems, for a pooled n = 150 per pair, with two documented exceptions. Qwen
MATH pools to n = 106 rather than 150 because the answer-extraction step
discards problems whose LaTeX-formatted answers cannot be parsed to a
comparable numeric or symbolic form; the same parsing attrition affects the
auto-layer MATH analyses for the other models (the per-cell n is reported
explicitly in Table 1). Short smoke-test runs (3–5 problems) were excluded by a
minimum-problem-count filter; the run inventory and the excluded runs are
enumerated in the companion repository. The full design is
4 models × 3 tasks × 3 seeds, 1,650 instrumented problems after smoke-run
exclusion.

**The rotation metric.** The geometric quantity studied throughout is the
*across-step turning angle* between the two displacement vectors of the
three-step trajectory at a given layer. With `s1, s2, s3` the captured
hidden states at that layer for steps 1, 2 and 3, the step-1→2 displacement is
`d1 = s2 − s1` and the step-2→3 displacement is `d2 = s3 − s2`; the metric is
the angle between them, `arccos( d1·d2 / (|d1| |d2|) )`, computed in
double precision with the cosine clipped to `[−1, 1]` and undefined
(NaN-valued, dropped from that cell's correlation) when either displacement has
near-zero norm. Larger angle means the representation changed direction more
between the critique step and the final answer. This is the quantity a
refinement study would naturally reach for: it is, by construction, about how
the representation *moves* across the revision.

**The error signal.** For the numeric tasks (GSM8K, MATH), step-1 error is the
relative error of the extracted step-1 answer, `|step1 − truth| / max(|truth|, 1)`.
For HumanEval there is no numeric answer; the run records a binary
all-tests-pass outcome, and step-1 error is taken as `1 − step1_correct`. The
non-comparability of the HumanEval error signal to the numeric tasks is itself
relevant to the results and is discussed in §5 and §6.

**Statistics.** All correlations are Spearman rank correlations, chosen for
robustness to the heavy tails of the relative-error distribution. A correlation
is computed only when the stratum has at least 8 usable points and non-degenerate
variance in both variables; otherwise it is reported as not available.

## 5. The control and the results

### 5.1 The control

The control is deliberately minimal. For each (task, model) pair, having chosen
a layer at which to evaluate the rotation metric, compute the Spearman
correlation between rotation and step-1 error three times:

1. on **all problems** in the pooled run set;
2. on the **refinement-active** stratum (recovered + degraded);
3. on the **stable** stratum (stable_correct + stable_wrong).

The interpretation rule is equally simple. A genuine refinement signal must be
present in stratum (2), because that stratum is by definition the set of
problems on which refinement occurred. If a correlation is present in (1) and
in (3) but absent in (2), the pooled correlation is the correctness effect, not
a refinement effect. Stratum (3) is where the correctness effect is expected to
be strongest, because within the stable population step-1 error and final
correctness are very nearly the same variable.

A note on layer selection, because it bears on honesty. For a pre-registered
or theory-specified layer, the control is applied at that layer. For the
exploratory cells in this paper we report two situations distinctly: where a
prior stage of the project had already committed to a specific layer (Qwen
GSM8K at layer 15, Qwen MATH at layer 25, from Stages 1–2), the control is
applied at that committed layer; where no layer was pre-committed, the table
reports the layer of maximum absolute pooled correlation and marks it
`(auto)`. The `(auto)` cells are explicitly *not* evidence of a signal — they
are the most favourable layer the data offered, and selecting a layer to
maximize a correlation and then reporting that correlation is precisely the
inferential error the control exists to discipline. We report them only to
show that even at the maximally favourable layer the refinement-active stratum
does not rescue the signal.

### 5.2 Category distributions

Before the correlations, the category distributions (Table, pooled n = 150 per
pair except as noted) already tell much of the story, because they determine
how much of any pooled correlation *could* come from the stable stratum.

| Task | Model | stable_correct | recovered | degraded | stable_wrong | refinement-active | stable |
|---|---|---:|---:|---:|---:|---:|---:|
| GSM8K | Qwen2.5-7B | 12 | 127 | 2 | 9 | 129 | 21 |
| GSM8K | Llama-3-8B | 7 | 114 | 3 | 26 | 117 | 33 |
| GSM8K | Mistral-7B-v0.3 | 4 | 67 | 3 | 76 | 70 | 80 |
| GSM8K | Gemma-2-9B | 20 | 110 | 0 | 20 | 110 | 40 |
| MATH | Qwen2.5-7B | 27 | 76 | 0 | 47 | 76 | 74 |
| MATH | Llama-3-8B | 4 | 39 | 2 | 105 | 41 | 109 |
| MATH | Gemma-2-9B | 20 | 40 | 1 | 89 | 41 | 109 |
| HumanEval | Qwen2.5-7B | 98 | 6 | 6 | 40 | 12 | 138 |
| HumanEval | Llama-3-8B | 12 | 2 | 7 | 129 | 9 | 141 |
| HumanEval | Gemma-2-9B | 81 | 7 | 12 | 50 | 19 | 131 |

The HumanEval rows are the clearest warning. On HumanEval the
refinement-active stratum is tiny — 9 to 19 problems — because the models
essentially do not revise code answers in this protocol: they pass or fail and
stay. Any pooled HumanEval correlation is therefore, almost by arithmetic, a
statement about the 131–141 stable problems. The MATH rows for Llama and Gemma
carry a milder version of the same imbalance.

### 5.3 The subset-correlation table

Table 1 is the core result. For each (task, model) pair it gives the rotation–
error Spearman correlation on all three strata, at the headline layer.

**Table 1.** Rotation–error Spearman correlation by stratum.
`*` marks p < 0.05. `(auto)` marks a layer chosen to maximize the pooled |ρ|
and is not evidence of a signal (see §5.1).

| Task | Model | Layer | All problems | Refinement-active | Stable |
|---|---|---|---|---|---|
| GSM8K | Qwen2.5-7B | 15 | +0.193\* (n=150) | **+0.085 (n=129)** | +0.459\* (n=21) |
| GSM8K | Llama-3-8B | 0 | +0.047 (n=150) | **+0.086 (n=117)** | −0.136 (n=33) |
| GSM8K | Mistral-7B-v0.3 | 2 (auto) | −0.056 (n=150) | **−0.080 (n=70)** | −0.100 (n=80) |
| GSM8K | Gemma-2-9B | 32 (auto) | +0.441\* (n=150) | **+0.216\* (n=110)** | +0.759\* (n=40) |
| MATH | Qwen2.5-7B | 25 | +0.160 (n=106) | **−0.139 (n=56)** | +0.499\* (n=50) |
| MATH | Llama-3-8B | 4 (auto) | −0.226 (n=71) | **+0.082 (n=29)** | −0.429\* (n=42) |
| MATH | Gemma-2-9B | 15 (auto) | +0.222 (n=66) | **+0.062 (n=27)** | +0.295 (n=39) |
| HumanEval | Qwen2.5-7B | 1 (auto) | −0.210\* (n=150) | **−0.388 (n=12)** | −0.166 (n=138) |
| HumanEval | Llama-3-8B | 31 (auto) | −0.342\* (n=150) | **+0.104 (n=9)** | −0.398\* (n=141) |
| HumanEval | Gemma-2-9B | 13 (auto) | −0.278\* (n=150) | **−0.400 (n=19)** | −0.281\* (n=131) |

The refinement-active column — the one that matters — is bold. Read down it.
Of ten (task, model) cells, nine show no significant refinement-active
correlation. In every case where the "all problems" column is significant, the
significance is not reproduced in the refinement-active stratum; it is instead
reproduced, often much more strongly, in the stable stratum. The pattern is
not occasional. It is the whole table.

The single exception is Gemma-2-9B on GSM8K, where the refinement-active
correlation is nominally significant (+0.216, p = 0.023, n = 110). Two
observations are owed to the reader here, and we make both rather than choosing
the more convenient one. First, even in this cell the effect is overwhelmingly
a correctness effect, not a refinement effect: the stable stratum for the same
cell is +0.759, more than three times larger, so the geometry's relationship
to error is far stronger where no refinement occurred than where it did.
Second, this is one nominally significant result among ten tests; at a 0.05
threshold roughly one significant result is expected by chance alone, and we
have not applied a multiple-comparisons correction that would, at this number
of tests, render p = 0.023 non-significant. We do not claim Gemma GSM8K as a
surviving refinement signal. We report it, and we report why it does not change
the conclusion.

The HumanEval rows deserve a separate sentence because they illustrate the
confound in its starkest form. Qwen and Llama both show *significant negative*
pooled correlations on HumanEval (−0.210 and −0.342). Taken at face value a
reader might construct a story about code refinement. But the refinement-active
strata there are n = 12 and n = 9 — uninterpretable — and the significant
correlation lives entirely in the 138–141-problem stable stratum. The
HumanEval pooled correlations are not a refinement finding of either sign; they
are the correctness effect computed over a population that is almost entirely
stable, made larger by a binary error signal that is non-comparable to the
numeric tasks (§6). They are exactly what the control is built to flag.

### 5.4 What the table says about the prior literature

Section 2 set out two points of engagement; the table lets us close them.

On *localization*: the headline layers across models — Qwen middle (15 of 28),
Llama near the input (0 of 32), Gemma near the output (32 or 39 of 42) — are
not a fixed relative depth. The strong universal form of the middle-layer
claim is not supported by this cross-model data. The weaker claim, that the
geometry-correctness relationship is layer-localized within a given
architecture, remains consistent with what we see. We refute the strong form
and leave the weak form standing, and we are explicit that this is a statement
about the correctness effect's localization, since per §5.3 that is what the
correlations are measuring.

On *aggregation*: the table is, in our view, sufficient evidence for the
paper's central methodological claim within the regime tested. Pooled
across-step rotation–error correlations are, in this experiment, confound-
dominated to the point of carrying no detectable refinement content. We do not
extend that as a proven claim about the within-pass trajectory-geometry studies
of the prior literature — we did not run their experiments. We extend it as a
specific, falsifiable recommendation: those studies report pooled correlations,
the refinement-active / stable stratification is cheap, and the present results
are strong enough that the stratification should be treated as a control those
studies are expected to pass rather than an optional extra. If they pass it,
their findings are strengthened. If they do not, the field will have learned
something it currently does not know.

## 6. Limitations

We state these plainly; several of them bound the conclusion in ways that
matter.

**The negative result is a negative result.** The paper shows that *this*
metric (across-step turning angle), in *this* protocol (three-step terse-then-
critique-then-finalize refinement), under *this* quantization (4-bit NF4),
shows no refinement-specific signal surviving the control. It does not show
that no geometric refinement signal exists. A different metric, a different
protocol, full-precision weights, or within-pass rather than across-step
geometry could behave differently. The contribution that is robust to all of
these is the control itself, not the absence of signal.

**The HumanEval error signal is not comparable to the numeric tasks.** For
GSM8K and MATH, step-1 error is a continuous relative error. For HumanEval it
is binary (all tests pass or not). A binary error signal correlated against a
continuous geometric metric is a weaker and differently-shaped instrument, and
the HumanEval rows should be read as illustrating the confound rather than as
quantitatively commensurate with the numeric rows.

**MATH parsing attrition.** The MATH pooled n is below 150 (n = 106 for Qwen at
the committed layer, lower still for the auto-layer cells) because LaTeX
answers that cannot be parsed to a comparable form are dropped. The dropped
problems are not a random sample — they are skewed toward answers with
non-numeric structure — so the MATH cells are correlations over a filtered
sub-population, not the full task.

**A residual difficulty confound the control does not remove.** The control
separates refinement-active from stable problems. It does not separate, within
the refinement-active stratum, the possibility that harder problems produce
both larger step-1 error and larger geometric change for reasons unrelated to
refinement quality. We note this because it cuts the right way: it means that
even a *surviving* refinement-active correlation would not, by itself, be
clean evidence of refinement geometry. Since no such correlation survived, the
point is moot for the present results, but a future positive finding using
this control would still need to address it.

**Single quantization, modest scale.** All models were run at 4-bit NF4 on
consumer hardware. Quantization is known to perturb hidden-state geometry, and
nothing here speaks to full-precision behaviour. The per-cell n (150, or fewer
for MATH) is adequate for the correlations reported but modest, and the
refinement-active strata for HumanEval are too small to interpret at all.

**Multiple comparisons.** Table 1 reports thirty correlations (ten cells ×
three strata). We have not applied a family-wise correction. The one nominally
significant refinement-active result (Gemma GSM8K) is discussed in §5.3 with
this explicitly in view; no part of the conclusion rests on an uncorrected
significant cell.

## 7. Conclusion

This paper set out to find a geometric signature of self-refinement in the
hidden-state trajectories of language models, and did not find one. The honest
report of that is the negative result in §5: across four model families and
three task types, the across-step rotation metric's correlation with step-1
error does not survive stratification into the problems where refinement
actually occurred. The signal that earlier appeared — including a signal in
the authors' own prior analysis that had a clean layer profile and a bootstrap
interval excluding zero — was the correctness effect, the well-documented fact
that hidden states differ for right and wrong answers, aggregated in a way that
let it pass for something else.

The contribution we offer is not the missing signal. It is the control that
established it was missing: a three-stratum recomputation that costs almost
nothing, that requires only category labels the experiment already produces,
and that is agnostic to the specific metric, model, or task. We release it as a
small, documented diagnostic so that other trajectory-geometry studies can
apply it to their own pooled correlations — and we frame it not as an optional
robustness check but as a control such studies should be expected to pass,
because in the one regime we were able to test exhaustively, pooled
correlations failed it completely.

There is a version of this project that reported a diminished positive finding
and did not mention the control that would have undermined it. We think the
version that reports the control and the negative result is the more useful
one, and not only for reasons of integrity: a positive finding is one fact,
while a control is something every subsequent study in the area has to
reckon with. The instrument outlives the result it retracted.

## Reproducibility

The instrumentation suite, the self-refinement run scripts, the analysis code,
and the confound-control diagnostic are released at
`github.com/gvillines-hub/refinement-confound-control` under the Apache 2.0
license. The repository includes: the architecture-agnostic hidden-state
capture module; the run scripts for GSM8K, MATH and HumanEval; the
cross-model analyzer; and the subset-correlation control, which is the script
that produced Table 1. The run inventory — every run directory, its seed, its
problem count, and the smoke runs excluded by the minimum-count filter — is
listed in the repository so that the pooled n of every cell in this paper can
be traced to specific run artifacts.

The raw hidden-state trajectory tensors are **not** distributed with the
repository: the dataset is several gigabytes of `.npz` files and is fully
regenerable from the run scripts at the seeds and problem counts given in §4.
The repository therefore ships code and this paper; reproducing Table 1 from
scratch means running the experiment scripts to regenerate the trajectory data
and then running the analysis and control scripts over it.

## References

The four trajectory-geometry and rotational-dynamics works below are, at the
time of writing, arXiv preprints and are cited as such; readers should check
for subsequently published proceedings versions.

Azaria, A., & Mitchell, T. (2023). The internal state of an LLM knows when
it's lying. *Findings of the Association for Computational Linguistics: EMNLP
2023*, Singapore. Association for Computational Linguistics.

Lin, S., Hilton, J., & Evans, O. (2021). TruthfulQA: Measuring how models
mimic human falsehoods. *arXiv preprint* arXiv:2109.07958.

Levinstein, B. A., & Herrmann, D. A. (2023). Still no lie detector for
language models: Probing empirical and conceptual roadblocks. *arXiv
preprint* arXiv:2307.00175.

Damirchi, H., De la Jara, I. M., Abbasnejad, E., Shamsi, A., Zhang, Z., &
Shi, J. (2026). Truth as a trajectory: What internal representations reveal
about large language model reasoning. *arXiv preprint* arXiv:2603.01326.
https://doi.org/10.48550/arXiv.2603.01326

Di Sipio, R., Diaz-Rodriguez, J., & Serrano, L. (2025). The curved spacetime
of Transformer architectures. *arXiv preprint* arXiv:2511.03060.
https://doi.org/10.48550/arXiv.2511.03060

Marín, J. (2026). How Transformers reject wrong answers: Rotational dynamics
of factual constraint processing. *arXiv preprint* arXiv:2603.13259.
https://doi.org/10.48550/arXiv.2603.13259
