"""Pinned models, matched adapters, and explicit public warm-up."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lora import add_attention_lora
from .model import TOKENIZER, TOKENIZER_REVISION, load_model
from .science import masks, record_loss


def setup_model(device, config, family="mdlm"):
    torch.manual_seed(config["seed"])
    if family == "mdlm":
        model, masked_tokenizer = load_model(device)
        mask_id = masked_tokenizer.mask_token_id
    else:
        model = AutoModelForCausalLM.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                                      use_safetensors=True).to(device)
        mask_id = None
    # Use the unextended tokenizer for both model families when encoding clean text.
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    params = add_attention_lora(model, config.get("rank", 4), config.get("alpha", 4))
    if config.get("initial_adapter"):
        state = torch.load(config["initial_adapter"], map_location="cpu", weights_only=True)
        if state.keys() != params.keys():
            raise ValueError("Adapter keys differ from the selected model")
        with torch.no_grad():
            for name, parameter in params.items():
                value = state[name]
                if value.shape != parameter.shape:
                    raise ValueError(f"Wrong shape for adapter {name}")
                parameter.copy_(value)
    return model.eval(), tokenizer, params, mask_id


def warm_up(model, params, records, mask_id, device, steps, seed):
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.SGD(params.values(), lr=.01)
    for i in range(steps):
        tokens = torch.tensor([records[i % len(records)]], device=device)
        time = .001 + .999 * torch.rand(1, generator=rng)
        selected = masks(torch.rand((1,tokens.shape[1]), generator=rng), .999 * time)
        optimizer.zero_grad(set_to_none=True)
        record_loss(model,tokens,mask_id=mask_id,selected=selected,time=time).backward()
        optimizer.step()
