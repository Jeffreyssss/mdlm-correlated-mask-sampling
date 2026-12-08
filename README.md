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
Install `datasets==3.6.0` for the WikiText-103 workflow. The model loader
retrieves `kuleshov-group/mdlm-owt` and the GPT-2 tokenizer from pinned public
revisions. The autoregressive reference uses GPT-2 small. See `src/model.py`
for the revision identifiers. Pretrained weights are acquired by the loader.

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
duplicate token blocks across splits, and selects the configured number by
deterministic file order and within-document position. WikiText uses the upstream
split and top-level article headings. The dataset revision is pinned in `src/data.py`. Record the reported token-block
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

Part 2 uses the same full-vector estimates for clipped-reference squared error,
total bias, estimator-dependent bias, shared bias, and clipping rates. The bias
decomposition is vector-valued. Its squared-norm identity includes the reported
cross term. Relative thresholds multiply the median pooled-reference norm in
each condition. Compared methods share the same absolute cutoff. Joint execution
streams raw gradients by record and saves metrics, so a new threshold needs a
new gradient pass. Configure timesteps, counts, seed, strategy, even correlated
mask counts, and thresholds in JSON. Setting `warm_up_steps` and
`calibration_records` uses a disjoint public split. Optionally set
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
interruption recovery. Formal presets defer final-test evaluation. Run the
common clipping grid using separate configs and directories, then select from
public validation loss with `experiments.report --training ... --select-validation`.
Resume each selected checkpoint with `--evaluate-test` to produce held-out
metrics. The report calculates the DP gap against the corresponding seeded
non-private model using the same token splits and evaluation protocol.
MDLM SUBS loss upper-bounds NLL under its training objective. GPT-2 reports
next-token NLL.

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
