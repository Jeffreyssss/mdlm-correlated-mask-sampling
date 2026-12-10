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
   selected checkpoints on the held-out set. Example absolute cutoffs are
   0.05, 0.1, 0.25, 0.5, and 1.0, calibrated to cover heavy through light clipping
   at the selected training scale. Verify coverage using the observed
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
