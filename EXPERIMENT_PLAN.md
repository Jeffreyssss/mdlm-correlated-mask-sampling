# Experiment plan

## Research levels

- **Level 1.** Verify the genuine model and sampler, then estimate the
  conditional gradient error, variance, and covariance.
- **Level 2.** Evaluate clipping-aware error and bias with uncertainty. This
  is the minimum research deliverable and addresses the main question.
- **Level 3.** Compare matched-privacy utility, expected compute-matched K=1,
  and GPT-2 reference runs. Track evaluation counts and wall time.
- **Level 4.** Add seeds, checkpoints, mask counts, and more accurate bias
  estimation when they answer a specific outstanding question.

## Recommended sequence

1. Run mathematical checks, fixed-mask backend diagnostics, and the short
   gradient and training configurations. Confirm empty Poisson draws still
   use the Gaussian update and consume one accountant step.
2. Run the intermediate Part 1/2 configuration jointly. Use 64 records,
   32 repeats, and 512 initial draws per reference stream if runtime allows.
   Compare initialized and publicly warmed adapters separately. Measure
   reference split discrepancies at each budget before scaling.
3. Run the formal Part 1/2 presets: 128 records, 48 repeats, and 512 draws per
   reference stream at timesteps 0.25, 0.50, and 0.75, for the initialized and
   the publicly warmed adapter, then 0.1 and 0.9 on 64 of those records. They
   use a seed disjoint from step 2, which fixed the protocol, so they confirm
   rather than explore. The intermediate split distances did not fall as
   `1/sqrt(draws)` because rare single-mask gradients 100 to 350 times the
   typical norm dominate the mean, so more reference draws were not warranted.
   The runs instead save reference prefixes, every reference draw norm, and
   reference-free clipped moments. Thresholds are applied offline; the saved
   grid covers 0.5 to 8 times the median reference norm, where the clipping
   rate of the four-mask estimators falls from one to near zero. Report means
   with record bootstrap intervals alongside record medians and sign shares,
   repeat the tables on records with reliable references, and treat the
   unclipped and lightly clipped rows as dominated by extreme draws.
4. Run intermediate then formal Part 3 comparisons. Match preprocessing,
   optimizer configuration within family, adapter initialization, update
   count, evaluation masks, and the common clipping grid. Recalibrate sigma
   for target epsilon when q changes. Compare observed gradient counts with
   expected counts and measure wall time by model updates.
5. Test the full threshold grid on public validation before evaluating
   selected checkpoints on the held-out set. The Part 3 runs used absolute
   cutoffs of 0.05, 0.125, and 0.25. Verify coverage using the observed
   fraction clipped. Keep the unclipped gradient-analysis baseline.

## Formal Part 1/2 outcome

Step 3 ran with seed 1000, four masks, 48 repeats, and 512 draws per reference
stream. Changes are correlated relative to independent with 95% record
bootstrap intervals. Thresholds are multiples of the median reference norm; at
1x nearly every four-mask estimate is clipped, at 2x between 5% and about half
are. The variance ratio is the record median of unclipped correlated over
independent variance.

| Adapter | t | Records | Variance ratio | Clipped error, 1x | Clipped error, 2x | Estimator bias, 1x |
|---|---|---|---|---|---|---|
| initialized | 0.10 | 64 | 0.98 | -1.4% [-2.5, -0.4] | -2.1% [-3.5, -0.8] | -4.0% [-7.8, -0.4] |
| initialized | 0.25 | 128 | 0.94 | -3.5% [-4.5, -2.5] | -4.8% [-5.8, -3.8] | -9.8% [-13.9, -5.9] |
| initialized | 0.50 | 128 | 0.95 | -2.9% [-3.5, -2.1] | -5.2% [-6.1, -4.4] | -7.5% [-11.3, -3.8] |
| initialized | 0.75 | 128 | 0.99 | -1.2% [-1.7, -0.6] | -1.8% [-2.6, -1.0] | -4.8% [-7.4, -2.2] |
| initialized | 0.90 | 64 | 1.01 | -0.3% [-0.9, +0.3] | -1.2% [-2.5, +0.2] | -1.2% [-3.9, +1.5] |
| warmed | 0.10 | 64 | 0.94 | -2.0% [-2.6, -1.4] | -3.1% [-4.0, -2.1] | -4.2% [-6.0, -2.6] |
| warmed | 0.25 | 128 | 0.89 | -4.6% [-5.2, -4.0] | -8.0% [-8.8, -7.1] | -8.2% [-10.3, -5.7] |
| warmed | 0.50 | 128 | 0.81 | -10.9% [-11.5, -10.1] | -16.6% [-17.5, -15.7] | -22.6% [-25.0, -20.1] |
| warmed | 0.75 | 128 | 0.94 | -3.5% [-4.2, -2.8] | -5.3% [-6.5, -4.1] | -7.2% [-9.1, -5.3] |
| warmed | 0.90 | 64 | 0.98 | -0.3% [-1.2, +0.6] | -0.5% [-2.3, +1.3] | -0.9% [-2.8, +1.0] |

- The correlated estimator has lower clipped-reference error at timesteps 0.1
  to 0.75 in both adapter states. Across the 12 saved thresholds the interval
  excludes zero at all of them in five of those eight conditions; the
  exceptions are the loosest thresholds at 0.75 (4x and above initialized, 8x
  warmed) and at 0.1 initialized (4x and above). At 0.9 no difference is
  detectable. It is never significantly worse.
- The gain peaks at 0.5, where the two masks of a pair are exact complements,
  and grows after warm-up. The record-median variance ratio equals one plus the
  within-pair gradient correlation to within 0.02 in every condition, so that
  correlation, which depends on the timestep and the adapter state, sets the
  size of the effect.
- The estimator-dependent squared bias is significantly lower under heavy
  clipping, 1.25x and below, at every timestep except 0.9. With lighter
  clipping that bias is near zero for the typical record, the share of records
  where the correlated estimator is lower falls to about one half, and the
  methods cannot be separated. With the full reference it is never
  significantly higher.
- In the core runs, reference means over 128 or 256 draws move the
  clipped-error change by about 0.6 percentage points at most at any threshold. Restricting to records whose
  reference streams agree within half the reference norm moves it by at most
  1.1 points up to 2x and leaves the conclusions unchanged; at looser
  thresholds the initialized subsets are small and the change is noisier.
- The initialized results reproduce the intermediate run, which used another
  seed and other records, within 0.3 points at 1x. The warmed gains are one
  half to two thirds of the intermediate ones (-10.9% against -16.9% at 0.5),
  with a weaker within-pair correlation (-0.18 against -0.24). The two warmed adapters
  differ in seed and warm-up trajectory; which of these drives the difference
  was not isolated.
- Unclipped means and the lightly clipped bias rows remain dominated by rare
  gradient draws: mean and median disagree in sign in several conditions.

`results/` is not tracked. The tables come from `experiments.thresholds` and
`experiments.report --estimation` on each run directory.

## Formal Part 3 outcome

- The intermediate runs compared all seven methods at 0.25 for 100 updates
  and checked the two K=4 samplers at 0.05 and 0.125. For K=4 the three
  thresholds clipped roughly 96%, 15%, and 2% of sampled records, respectively.
  This grid already spanned heavy to light clipping in the K=4 pilot, so
  the formal runs kept 0.25 as the upper end.
- The formal comparison used 17 runs with seed 42 and 1,000 updates per run.
  The four private MDLM methods and private GPT-2 each used all three
  thresholds. Each model family had one non-private baseline.
  The DP runs targeted epsilon 6 at delta 1e-5. The compute-matched K=1
  method used an expected batch of 128 instead of 32 and recalibrated noise
  at the higher sampling rate.
- Of the three tested thresholds, 0.25 gave the lowest final public validation
  loss for all five DP methods. The primary held-out evaluation used those
  five checkpoints and both non-private baselines. A subsequent exploratory
  sensitivity analysis evaluated the remaining ten checkpoints at 0.05
  and 0.125. The primary threshold remained the one selected on validation.

**Primary held-out results.** DP gap is the loss difference from the
non-private baseline in the same model family. MDLM reports SUBS loss,
which upper-bounds NLL. GPT-2 reports next-token NLL.

| Method | Selected clip | Held-out loss | DP gap | Achieved ε | Gradient evaluations | Training time (min) |
|---|---:|---:|---:|---:|---:|---:|
| MDLM K=4 correlated | 0.25 | 5.005568 | 0.001475 | 5.999414 | 127,236 | 58.2 |
| MDLM K=4 independent | 0.25 | 5.005591 | 0.001498 | 5.999414 | 127,236 | 58.3 |
| MDLM K=1 | 0.25 | 5.006693 | 0.002600 | 5.999414 | 31,809 | 27.7 |
| MDLM compute-matched K=1 | 0.25 | 5.006600 | 0.002507 | 5.999755 | 127,514 | 89.5 |
| MDLM non-private | — | 5.004093 | — | — | 31,809 | 28.1 |
| GPT-2 DP | 0.25 | 4.070655 | 0.000026 | 5.999414 | 31,809 | 18.1 |
| GPT-2 non-private | — | 4.070629 | — | — | 31,809 | 18.0 |

**Clipping sensitivity.** Each cell shows held-out loss and the fraction of
sampled records clipped during training.

| Method | Clip 0.05 | Clip 0.125 | Clip 0.25 |
|---|---:|---:|---:|
| MDLM K=4 correlated | 5.010315 (97.19%) | 5.006599 (17.70%) | 5.005568 (3.60%) |
| MDLM K=4 independent | 5.010406 (97.46%) | 5.006650 (18.22%) | 5.005591 (3.83%) |
| MDLM K=1 | 5.011736 (97.78%) | 5.008856 (54.92%) | 5.006693 (12.18%) |
| MDLM compute-matched K=1 | 5.011732 (97.82%) | 5.008816 (54.90%) | 5.006600 (12.00%) |
| GPT-2 DP | 4.072531 (100.00%) | 4.071436 (99.49%) | 4.070655 (2.75%) |

Both K=4 methods had lower held-out loss than both K=1 methods at all three
thresholds. The correlated sampler had lower loss than the independent
sampler by 0.000091, 0.000051, and 0.000023 at 0.05, 0.125, and 0.25,
respectively. These differences were small, and their stability across seeds
remains untested.

## Outputs and interpretation

Retain configuration, adapter and input identity, reference split distances,
paired contrasts, and variance decompositions. Plot clipped-reference MSE,
bias components, and clipping rates. For training, report validation curves,
held-out loss, DP gap, epsilon and delta, actual mask evaluations, and runtime.
Use pointwise intervals for exploratory plots and specify a multiplicity policy
before confirmatory comparisons. Finite reference uncertainty and rare gradient
draws can obscure estimator differences. The sample variance identity is exact;
population ordering requires evidence beyond a single set of observed draws.

Formal runs require validated corpus acquisition and document separation,
backend checks for the target accelerator, sufficient reference convergence,
and reviewed privacy assumptions if data or resulting artifacts are private.
