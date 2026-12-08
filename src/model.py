"""Load the official MDLM checkpoint with FP32 PyTorch attention."""
import importlib
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

CHECKPOINT = "kuleshov-group/mdlm-owt"
REVISION = "d0958fa851335ece6c15260ce0025f030673c0fb"
TOKENIZER = "openai-community/gpt2"
TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def adapt_attention(source, *, use_jit=True):
    """Adapt the pinned source without changing the architecture or weights."""
    source = source.replace("import flash_attn\nimport flash_attn.layers.rotary\n", "")
    if not use_jit:
        # The upstream TorchScript fuser cannot execute on Apple MPS.
        source = "".join(
            line for line in source.splitlines(keepends=True)
            if not line.startswith(("torch._C._jit_", "@torch.jit.script"))
        )
        # TorchScript captured the first modulate definition before its name was reused.
        source = source.replace("  return modulate(x, shift, scale)",
                                "  return x * (1 + scale) + shift")
    start = source.index("  cos = cos[", source.index("def apply_rotary_pos_emb"))
    end = source.index("# function overload", start)
    # Cached RoPE rotates Q and K by split halves and leaves V unchanged.
    source = source[:start] + "  return qkv * cos + rotate_half(qkv) * sin\n\n\n" + source[end:]

    start = source.index("    qkv = rearrange(qkv, 'b s ... -> (b s) ...')")
    end = source.index("    x = bias_dropout_scale_fn", start)
    source = source[:start] + """    if seqlens is not None:
      raise ValueError("This backend requires dense, unpadded token blocks.")
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    x = rearrange(x, 'b h s d -> b s (h d)')

""" + source[end:]
    return source.replace(
        "with torch.cuda.amp.autocast(dtype=torch.bfloat16):",
        'with torch.amp.autocast("cuda", enabled=False):',
    ).replace("torch.cuda.amp.autocast(enabled=False)", 'torch.amp.autocast("cuda", enabled=False)')


def load_model(device):
    """Load all original weights and reconstruct the original GPT-2 vocabulary."""
    config_file = Path(hf_hub_download(CHECKPOINT, "configuration_mdlm.py", revision=REVISION))
    model_file = Path(hf_hub_download(CHECKPOINT, "modeling_mdlm.py", revision=REVISION))
    with tempfile.TemporaryDirectory(prefix="mdlm_") as directory:
        package = Path(directory)
        (package / "__init__.py").touch()
        (package / config_file.name).write_bytes(config_file.read_bytes())
        source = adapt_attention(model_file.read_text(), use_jit=device.type != "mps")
        (package / model_file.name).write_text(source)
        sys.path.insert(0, str(package.parent))
        try:
            model_class = importlib.import_module(f"{package.name}.modeling_mdlm").MDLM
        finally:
            sys.path.pop(0)

    model, loading = model_class.from_pretrained(
        CHECKPOINT, revision=REVISION, use_safetensors=True,
        torch_dtype=torch.float32, output_loading_info=True,
    )
    if any(loading.values()):
        raise RuntimeError(f"Checkpoint weights did not match: {loading}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    # Upstream appends a virtual absorbing state after the GPT-2 vocabulary.
    mask_id = tokenizer.vocab_size
    tokenizer.add_special_tokens({"mask_token": "[MASK]"})
    if tokenizer.mask_token_id != mask_id or len(tokenizer) != model.config.vocab_size:
        raise RuntimeError("Tokenizer and checkpoint vocabularies do not match.")
    return model.to(device).train(), tokenizer


def diffusion_loss(model, tokens, mask_id, generator):
    """Compute the official continuous-time SUBS objective for dense blocks."""
    batch_size = tokens.shape[0]
    uniform = torch.rand(batch_size, device=generator.device, generator=generator).to(tokens.device)
    # Upstream stratifies timesteps across the batch. At batch size 1 this is uniform.
    strata = torch.arange(batch_size, device=tokens.device)
    time = 0.001 + 0.999 * (uniform + strata) / batch_size
    mask_probability = 0.999 * time
    selected = torch.rand(tokens.shape, device=generator.device, generator=generator).to(tokens.device)
    selected = selected < mask_probability[:, None]
    return subs_loss(model, tokens, mask_id, selected, time)


def subs_loss(model, tokens, mask_id, selected, time):
    """Evaluate the same SUBS objective using a supplied mask and timestep."""
    sigma = -torch.log1p(-0.999 * time)
    corrupted = tokens.masked_fill(selected, mask_id)
    logits = model(input_ids=corrupted, timesteps=sigma, return_dict=False)

    # SUBS copies unmasked tokens with probability 1 and excludes the mask class.
    clean_logits = logits[..., :mask_id]
    target_logits = clean_logits.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    nll = clean_logits.logsumexp(dim=-1) - target_logits
    # For log-linear noise, sigma'(t) / expm1(sigma(t)) simplifies to 1 / t.
    loss = (nll.masked_fill(~selected, 0) / time[:, None]).mean()
    return loss, corrupted, logits, time
