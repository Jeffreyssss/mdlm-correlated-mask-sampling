# Masks Are Free, Clipping Is Not

Correlated mask sampling for differentially private masked diffusion language
models. Averaging masks within a record changes the gradient estimator.
Clipping is nonlinear, so its interaction with that change is an empirical
question.

1. Does correlated masking improve gradient estimation at equal mask count?
2. How does clipping change the relative behavior of the estimators?
3. Do gradient-level differences carry over to held-out utility at matched
   record-level privacy budgets, including an autoregressive reference?

## Setup

Use Python 3.9 or later and install `requirements.txt` in a project environment.
It includes `datasets` for the WikiText-103 workflow. The model loader
retrieves `kuleshov-group/mdlm-owt` and the GPT-2 tokenizer from pinned public
revisions. The autoregressive reference uses GPT-2 small. See `src/model.py`
for the revision identifiers. Pretrained weights are acquired by the loader.
Dependency pins and supported version ranges are in
[`requirements.txt`](requirements.txt).

Select `cpu`, `mps`, or `cuda` explicitly. For MPS run with
`PYTORCH_ENABLE_MPS_FALLBACK=0`. CUDA disables TF32 in matrix multiplication.
The model runs in FP32 and uses bidirectional SDPA for MDLM attention. The
pinned source adaptation preserves the RoPE layout, attention scaling, and
attention dropout setting. MPS uses eager execution for its modulation helpers.

Without `--data` the loaders use the official WikiText-103 raw splits
from `Salesforce/wikitext`. Treat this as a public proxy corpus. Alternatively
supply a directory with `train/`, `validation/`, `test/`, and, if needed,
`calibration/`, with one UTF-8 text file per document. Keep entire documents in
disjoint splits. Smoke runs can use distinct public Gutenberg titles for the
splits. Use the same files for comparable models. Preparation tokenizes with
GPT-2, makes nonoverlapping unpadded blocks within each document, removes exact
duplicate token blocks across splits, and selects the configured number
round-robin over a seeded document order. Each pass takes one unused, randomly
positioned block from every document that still has one, so records span as
many documents as the split allows, and a smaller count is a prefix of a larger
one. The order follows `seed`, or `data_seed` when set, which keeps the data
fixed while other seeds vary. WikiText uses the upstream splits with top-level
article headings as document boundaries and reads articles on demand. It has no
calibration split, so every tenth upstream train article is reserved for
`calibration` and never offered to `train`. The dataset revision is pinned in
`src/data.py`. Record the reported token-block
hash for formal comparisons. The training privacy unit is
one already prepared token block. Documents and users can contribute multiple
blocks.

## Experiments

Shared implementations live in `src/`. Entry points live in `experiments/`,
configurations in `configs/`, and inexpensive checks in `tests/`.
Use fresh output directories. The following examples accept an optional
`--data PUBLIC_TEXT_ROOT` for commands that load text.

```sh
python -m unittest discover -s tests -v
python -m experiments.analysis --part both --config configs/analysis-smoke.json --device cpu --out results/gradient
python -m experiments.analysis --part 1 --config configs/analysis-smoke.json --device cpu --out results/part1
python -m experiments.analysis --part 2 --config configs/analysis-smoke.json --device cpu --out results/part2
python -m experiments.report --clipping results/gradient/part2/t-0.5.json --out results/clipping-figure
python -m experiments.report --estimation results/gradient --out results/estimation-table
python -m experiments.thresholds --run results/gradient --multipliers 1 1.5 2 3 --out results/gradient-thresholds
python -m experiments.diagnostics --config configs/analysis-smoke.json --devices cpu --out results/numerics
python -m experiments.train --config configs/train-smoke.json --method mdlm_public --device cpu --out results/public
python -m experiments.train --config configs/train-smoke.json --method mdlm_dp_k1 --device cpu --out results/private
python -m experiments.report --training results/public/training.json results/private/training.json --out results/training-table
```

Part 1 uses two independent reference streams and pointwise paired record
bootstrap intervals. It reports relative error, cosine, exact positional
variance decomposition, mask covariance, gradient covariance, norm statistics,
and leave-one-record-out contrasts. It accumulates empirical references in
float64. The reference is a Monte Carlo estimate.

Single-mask gradients are heavy-tailed. The 99th percentile of the norm is two
to four times the record's median, yet rare masks give a gradient hundreds of
times larger at an ordinary loss value. In the formal runs at timesteps 0.25
to 0.75, with 131,072 draws per timestep, the 99.9th percentile is 29 to 76
times the median at initialization and 5 to 11 times after warm-up, the
largest draws are 550 to 1,070 times it, and the largest 0.1% of draws carry
86 to 93% of the summed squared relative norm. In the cases examined most of
such a gradient lies in the first two attention blocks, and float64 reproduces
it. A few such draws carry most of the unclipped variance and can move a
512-draw reference by its own norm, so unclipped means have wide intervals and
the split distance need not fall as `1/sqrt(draws)`.
`experiments.report --estimation` therefore adds record medians to the Part 1
table: the per-record variance ratio, the within-pair gradient correlation, and
the share of records with unreliable references. It also writes the tail of
the single-mask norm relative to the record median as `tails.csv` and
`tails.pdf`, from every reference draw when the run saved them.

Part 2 uses the same full-vector estimates for clipped-reference squared error,
squared total bias, squared estimator-dependent bias, squared shared bias, and
clipping rates. Every squared quantity is an inner product between distinct
repeats and between the two reference streams, so Monte Carlo noise in the
estimates or in the reference does not inflate it. The squared norm of a sample
mean would carry a `tr(Cov)/R` floor that is larger for the higher-variance
estimator; that removed term is reported as `noise_floor`. The estimates are
unbiased for the target `E[clip(reference stream)]` and can be negative. The
unclipped row is a control whose squared biases are zero in expectation. The
decomposition `total = estimator + shared + cross` is vector-valued and holds
exactly with the reported cross term. Relative thresholds multiply the median pooled-reference norm in
each condition. Compared methods share the same absolute cutoff. Joint execution
streams raw gradients by record and saves metrics. Part 2 also saves `t-*.npz`
with each record's Gram matrix of the estimates and their products with the two
reference streams. Clipping only rescales a vector, so these determine every
Part 2 metric at any threshold without a new gradient pass.
`experiments.thresholds` recomputes the tables from that file for a new
threshold grid, for the reference means over a saved prefix of the draws
(`--reference-draws`), or for the records whose two reference streams agree
(`--max-split-distance`). It adds the median paired difference and the share of
records where the correlated estimator is lower, which a few extreme records
cannot move. Three quantities need no reference. `signal_squared` and
`variance` estimate `||E[clip(estimate)]||^2` and `tr Cov(clip(estimate))`.
`expected_difference_squared` estimates `||E[clip(correlated)] -
E[clip(independent)]||^2`, the squared difference of the two
estimator-dependent bias vectors, from products between distinct repeats. The
file also holds the norm of every reference draw. Each run saves the analysed
adapter as `adapter.pt`. Progress is printed
per record. Configure timesteps, counts, seed, strategy, even correlated
mask counts, and thresholds in JSON. Setting `warm_up_steps` and
`calibration_records` uses a disjoint public split.
`configs/analysis-intermediate-warm.json` repeats the intermediate analysis
after 2,000 public warm-up steps, where about a fifth of the squared gradient
lies in the LoRA `A` matrices; at initialization that share is zero because `B`
is zero. The formal presets use a seed, records, and masks disjoint from the
intermediate runs that fixed their protocol: `analysis-formal.json` and
`analysis-formal-warm.json` for timesteps 0.25, 0.5, and 0.75, and the two
`-edge` presets for 0.1 and 0.9 on the first 64 of the same records, the warm
one loading `results/formal-warm/adapter.pt`. Optionally set
`initial_adapter` to a user-supplied tensor-only PyTorch mapping from trainable
parameter names to tensors. The default regenerates a matched seeded
initialization; rank and alpha are configurable.

Part 3 supports `mdlm_public`, `mdlm_dp_k1`, `mdlm_dp_independent`,
`mdlm_dp_correlated`, `mdlm_dp_compute`, `gpt2_public`, and `gpt2_dp`.
Use `configs/train-matched-smoke.json` for a short matched-budget run and for
the compute-matched method. The latter uses four times the expected batch and
recalibrates noise for the resulting sampling rate and total updates. All
methods log gradient evaluation counts as mask-specific gradients. Vectorized
K-mask evaluation uses one backward for their mean.

A training run writes metric JSON and an atomic state checkpoint. Continue
with the same arguments plus `--resume`. Use `--stop-after STEP` to exercise
interruption recovery. CUDA runs record the GPU models used for training
across resumed sessions and the GPU model used for the final test. The
training report includes both fields. Formal presets defer final-test evaluation.
The report also includes the actual mask count, expected batch size, accounted
updates, and the fraction of sampled records clipped across the run. Add
`--check-matched` to a training report for one cohort to verify the two
K=4 samplers at each common threshold, plus the K=1 controls when supplied.
This check uses an absolute tolerance of 0.002 for achieved epsilon.
New runs log validation loss before the first update. The training report
shows update-loop and validation time separately alongside total training
time. Runs resumed from older checkpoints leave the timing breakdown blank
when the earlier portion was unmeasured.
Run the common clipping grid using separate configs and directories, then select from
public validation loss with `experiments.report --training ... --select-validation`.
Resume each selected checkpoint with `--evaluate-test` to produce held-out
metrics. The report calculates the DP gap against the corresponding seeded
non-private model using the same token splits and evaluation protocol.
MDLM SUBS loss upper-bounds NLL under its training objective. GPT-2 reports
next-token NLL.

### Reproduce formal Parts 1 and 2

Run `python -m experiments.analysis --part both` with each preset below.
The four presets use seed 1000. For MPS, use `--device mps` and
`PYTORCH_ENABLE_MPS_FALLBACK=0`.

| Config under `configs/` | Output directory |
|---|---|
| `analysis-formal.json` | `results/formal` |
| `analysis-formal-warm.json` | `results/formal-warm` |
| `analysis-formal-edge.json` | `results/formal-edge` |
| `analysis-formal-warm-edge.json` | `results/formal-warm-edge` |

Run the warm preset before the warm-edge preset, which loads
`results/formal-warm/adapter.pt`. Use `experiments.thresholds` and
`experiments.report --estimation` as shown above to generate the summaries.

### Reproduce formal Part 3

Use `configs/train-formal.json` as the template. Make one copy per threshold
(`0.05`, `0.125`, and `0.25`) and change only `clip`. Run
`mdlm_dp_independent`, `mdlm_dp_correlated`, `mdlm_dp_k1`,
`mdlm_dp_compute`, and `gpt2_dp` at each threshold. Run `mdlm_public` and
`gpt2_public` once each with the base config. Use a separate output directory
per method and threshold.

```sh
python -m experiments.train --config configs/train-formal.json --method mdlm_dp_correlated --device cuda --out results/part3/mdlm_dp_correlated-0.25
MPLBACKEND=Agg python -m experiments.report --training results/part3/*/training.json --check-matched --select-validation --out results/part3-validation
python -m experiments.train --config configs/train-formal.json --method mdlm_dp_correlated --device cuda --out results/part3/mdlm_dp_correlated-0.25 --resume --evaluate-test
```

The commands show one training run, validation selection after all 17 runs,
and one held-out evaluation. Repeat the evaluation command for each checkpoint
listed in `results/part3-validation/selected.csv`, using its original config,
method, and output directory. Pass those seven updated training reports to
`experiments.report --training` with `--out results/part3-held-out` for the
primary held-out table. For the sensitivity analysis, evaluate the other ten
checkpoints and pass all 17 reports to the same command with
`--out results/part3-held-out-full-grid`. See
[the experiment plan](EXPERIMENT_PLAN.md) for the observed results.

In the reported runs, all five DP methods selected 0.25, and both non-private
baselines used the base config. With the directory naming above, this command
summarizes the seven evaluated reports:

```sh
MPLBACKEND=Agg python -m experiments.report --training results/part3/*-0.25/training.json --out results/part3-held-out
```

## Privacy and interpretation

For each update, include each record independently with public probability
`q`. Average its mask gradients, clip the complete adapter vector to norm
`C`, sum clipped vectors, and add independent Gaussian noise with coordinate
standard deviation `sigma*C`. Normalize by the fixed public expected batch
size `q*N`. Apply the same noise and accounting on an empty draw. Under
add/remove adjacency on prepared blocks and fixed public calibration and
normalization parameters, the clipped sum has sensitivity `C`. The Opacus RDP
accountant composes Poisson-sampled Gaussian updates at the actual `q`, using
the configured delta.

This is a public-data research runner with deterministic debugging randomness.
Genuinely private use requires appropriate secret randomness, a verified
preprocessing adjacency model, and accounting for all released data-dependent
evaluations, model selection, and runs. Raw training diagnostics and checkpoint
randomness state are public-proxy tools. Formal guarantees require review of
the entire release procedure.

The MDLM schedule is log-linear, with `p=0.999*t` and loss weight `1/t`.
Within a record, all masks share a timestep. The correlated sampler uses
`U<p` and `U>1-p` with independent uniforms between pairs. Both have Bernoulli
marginals. Mask anticorrelation and gradient covariance describe different
quantities. Bootstrap intervals are pointwise, conditional on the reference
and selected records. Rare gradients and within-document dependence warrant
larger reference budgets and document-level sensitivity checks. Compare
accelerators with fixed token IDs and masks; small elementwise gradient
differences can remain. CUDA parity and formal long-run reliability require
independent validation.

Scientific references include Sahoo et al., *Simple and Effective Masked
Diffusion Language Models* (NeurIPS 2024), Jia et al., *Bringing Stability to
Diffusion* (ICLR 2026), and Abadi et al., *Deep Learning with Differential
Privacy* (CCS 2016). The runtime model code is retrieved from its pinned
upstream model release and remains subject to its upstream terms.

### Reused code and models

The experiments reuse the pretrained
[MDLM model and upstream implementation](https://huggingface.co/kuleshov-group/mdlm-owt),
[GPT-2 weights and tokenizer](https://huggingface.co/openai-community/gpt2),
[WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), and the
[Opacus](https://github.com/pytorch/opacus) RDP accountant. This repository
implements the sampling comparisons, clipping-aware gradient analysis, and
matched-budget fine-tuning and evaluation. The MDLM loader adapts the
upstream attention implementation for the supported PyTorch backends.

## Use of AI tools

LLM tools assisted with implementing and checking experiment code, preparing
figures and notebook commands, and drafting and editing documentation and
the report. The authors designed the experiments and are responsible for
the submitted code, results, and conclusions.
