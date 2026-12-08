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
3. Run up to 128 records and 32–64 repeats, with 1,024 or more reference draws
   per stream when convergence warrants. Use multiple timesteps including
   0.25, 0.50, and 0.75. Vary one factor at a time. Report extreme observations
   in the primary analysis and use leave-one-record-out sensitivity. For
   clustered samples repeat uncertainty estimation at the document level.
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
