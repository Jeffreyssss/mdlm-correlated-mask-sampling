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


def clipping_metrics(estimates, reference, threshold):
    def clipped(x):
        if math.isinf(threshold):
            return x
        return x * np.minimum(1, threshold / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30))
    target = clipped(reference)
    values = clipped(estimates)
    estimator = values.mean(0) - target
    shared = target - reference
    return dict(mse=float(np.square(values-target).sum(-1).mean()),
                total_bias=float(np.linalg.norm(estimator+shared)),
                estimator_bias=float(np.linalg.norm(estimator)),
                shared_bias=float(np.linalg.norm(shared)),
                cross_term=float(2 * np.sum(estimator*shared)),
                rate=float((np.linalg.norm(estimates,axis=-1)>threshold).mean()))


def paired_interval(values, seed=991):
    values = np.asarray(values)
    ids = np.random.default_rng(seed).integers(0, len(values), size=(4000,len(values)))
    return [float(values.mean()), *np.quantile(values[ids].mean(1), [.025,.975]).tolist()]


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
