"""Record-level Poisson-sampled Gaussian DP-SGD for public-data studies."""
import torch
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

from .science import clip


def poisson_indices(n, q, generator):
    return (torch.rand(n, generator=generator) < q).nonzero().flatten().tolist()


def private_update(record_gradients, zero, threshold, sigma, expected_batch, generator):
    """Clip complete record averages; add Gaussian noise once to their sum."""
    total = zero.clone()
    clipped = 0
    for gradient in record_gradients:
        clipped += int(gradient.norm().item() > threshold)
        total.add_(clip(gradient, threshold))
    noise = torch.randn(total.shape, generator=generator, dtype=total.dtype)
    return (total + noise.to(total.device) * (sigma * threshold)) / expected_batch, clipped


def calibrated_noise(epsilon, delta, q, steps):
    return get_noise_multiplier(target_epsilon=epsilon, target_delta=delta, sample_rate=q,
                                steps=steps, accountant="rdp", epsilon_tolerance=0.001)


def account(accountant, sigma, q):
    accountant.step(noise_multiplier=sigma, sample_rate=q)
