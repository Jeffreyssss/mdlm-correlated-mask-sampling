"""Mask distributions and vector statistics shared by all experiments."""
import hashlib
import math

import numpy as np
import torch

from .model import subs_loss


def device_for(name):
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    return torch.device(name)


def masks(uniform, probability, correlated=False):
    """Convert [K, L] uniforms into masks with identical Bernoulli marginals."""
    if not correlated:
        return uniform < probability
    if uniform.shape[0] % 2:
        raise ValueError("Correlated sampling requires an even mask count")
    first = uniform[::2]
    return torch.stack((first < probability, first > 1 - probability), dim=1).flatten(0, 1)


def record_loss(model, tokens, *, mask_id=None, selected=None, time=None):
    if mask_id is None:
        return model(input_ids=tokens, labels=tokens).loss
    count = selected.shape[0]
    return subs_loss(model, tokens.expand(count, -1), mask_id, selected.to(tokens.device),
                     time.to(tokens.device).expand(count))[0]


def flat_gradient(loss, params):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)]).detach()


def clip(vector, threshold):
    length = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector * (threshold / length.clamp_min(1e-30)).clamp(max=1)


def variance_terms(draws):
    """Exact decomposition with positional centering and R−1 normalization."""
    centered = draws - draws.mean(axis=0)
    slots = centered.transpose(1, 0, 2).reshape(draws.shape[1], -1)
    matrix = torch.from_numpy(np.ascontiguousarray(slots))
    gram = (matrix @ matrix.T).numpy() / (len(draws) - 1)
    direct = np.square(centered.mean(axis=1)).sum() / (len(draws) - 1)
    np.testing.assert_allclose(gram.mean(), direct, rtol=1e-9, atol=1e-13)
    within = float(np.mean([gram[i,i+1] for i in range(0, len(gram)-1, 2)])) if len(gram)>1 else None
    return dict(marginal_variances=np.diag(gram).tolist(), covariance=gram.tolist(),
                within_pair_covariance=within, mean_variance=float(direct),
                largest_mask_norm=float(np.linalg.norm(draws, axis=-1).max()))


def clipping_statistics(estimates, references):
    """Inner products that determine every clipping metric at any threshold.

    Clipping only rescales a vector, so the R x R Gram matrix of the estimates,
    their products with the two references, and the three reference products
    are sufficient. Storing them lets thresholds be applied offline.
    """
    first, second = references
    return dict(gram=estimates @ estimates.T, first=estimates @ first, second=estimates @ second,
                references=np.array([first @ first, second @ second, first @ second]))


def clipping_metrics_from_statistics(statistics, threshold):
    """Clipped-reference error and the squared bias decomposition for one record.

    The estimates are R independent draws and the two references are
    independent estimates of the same expected gradient. Every squared quantity
    is an inner product between distinct repeats and between the two
    references, so Monte Carlo noise in either does not inflate it: the squared
    norm of a sample mean would otherwise carry a tr(Cov)/R floor that is
    larger for the higher-variance estimator. The results are unbiased for the
    target E[clip(reference)] and can therefore be negative. They satisfy
    total = estimator + shared + cross exactly.

    signal_squared and variance need no reference: they estimate
    ||E[clip(estimate)]||^2 and tr Cov(clip(estimate)) from the Gram matrix.
    """
    def scale(squared_norm):
        return np.minimum(1, threshold / np.maximum(np.sqrt(squared_norm), 1e-30))
    gram = statistics["gram"]
    first_first, second_second, first_second = statistics["references"]
    squared_norms = np.diag(gram)
    repeats = len(gram)
    s, u, w = scale(squared_norms), scale(first_first), scale(second_second)
    mean_mean = s @ gram @ s / repeats**2
    mean_first, mean_second = s @ statistics["first"] / repeats, s @ statistics["second"] / repeats
    scatter = np.sum(s**2 * squared_norms) - repeats * mean_mean
    # Mean over r != s of <v_r - x, v_s - y> equals <mean - x, mean - y> - floor.
    floor = scatter / (repeats * (repeats - 1))
    estimator = mean_mean - w * mean_second - u * mean_first + u * w * first_second
    return dict(mse=float(estimator + scatter / repeats),
                total_bias_squared=float(mean_mean - mean_second - mean_first + first_second - floor),
                estimator_bias_squared=float(estimator - floor),
                shared_bias_squared=float((u - 1) * (w - 1) * first_second),
                cross_term=float((w - 1) * (mean_second - u * first_second)
                                 + (u - 1) * (mean_first - w * first_second)),
                noise_floor=float(floor),
                signal_squared=float(mean_mean - floor),
                variance=float(scatter / (repeats - 1)),
                rate=float((np.sqrt(squared_norms) > threshold).mean()))


def clipping_metrics(estimates, references, threshold):
    return clipping_metrics_from_statistics(clipping_statistics(estimates, references), threshold)


def clipped_difference_squared(first, second, cross, threshold):
    """Unbiased ||E[clip(a)] - E[clip(b)]||^2 for two estimators, without a reference.

    first and second are the R x R Gram matrices of the two estimators and
    cross[r, s] = <a_r, b_s>. Repeat r of both may share masks, so only
    products between distinct repeats enter. This is the squared difference of
    their estimator-dependent clipping bias vectors, since both share the
    target. It can be negative.
    """
    def scale(gram):
        return np.minimum(1, threshold / np.maximum(np.sqrt(np.diag(gram)), 1e-30))

    def distinct(matrix, left, right):
        scaled = left[:, None] * matrix * right[None, :]
        return (scaled.sum() - np.trace(scaled)) / (len(matrix) * (len(matrix) - 1))

    a, b = scale(first), scale(second)
    return float(distinct(first, a, a) + distinct(second, b, b) - 2 * distinct(cross, a, b))


def paired_interval(values, seed=991):
    values = np.asarray(values)
    ids = np.random.default_rng(seed).integers(0, len(values), size=(4000,len(values)))
    return [float(values.mean()), *np.quantile(values[ids].mean(1), [.025,.975]).tolist()]


def median_interval(values, seed=991):
    """Median with a record bootstrap interval; robust to the rare extreme gradient draws."""
    values = np.asarray(values)
    ids = np.random.default_rng(seed).integers(0, len(values), size=(4000,len(values)))
    return [float(np.median(values)), *np.quantile(np.median(values[ids],axis=1), [.025,.975]).tolist()]


def adapter_digest(parameters):
    digest = hashlib.sha256()
    for name, tensor in sorted(parameters.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
