"""End-to-end public-proxy training with explicit record-level aggregation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from src.data import load_splits
from src.model import CHECKPOINT, REVISION, TOKENIZER, TOKENIZER_REVISION
from src.privacy import RDPAccountant, account, calibrated_noise, poisson_indices, private_update
from src.science import adapter_digest, device_for, flat_gradient, masks, record_loss, synchronize
from src.setup import setup_model, warm_up

METHODS = {
    "mdlm_public": ("mdlm", False, 1, False, 1),
    "mdlm_dp_k1": ("mdlm", True, 1, False, 1),
    "mdlm_dp_independent": ("mdlm", True, 4, False, 1),
    "mdlm_dp_correlated": ("mdlm", True, 4, True, 1),
    "mdlm_dp_compute": ("mdlm", True, 1, False, 4),
    "gpt2_public": ("gpt2", False, 1, False, 1),
    "gpt2_dp": ("gpt2", True, 1, False, 1),
}


def evaluate(model, data, mask_id, device, draws, seed):
    rng = torch.Generator().manual_seed(seed)
    values = []
    with torch.no_grad():
        for ids in data:
            tokens = torch.tensor([ids], device=device)
            times = .001 + .999 * torch.rand(draws if mask_id is not None else 1, generator=rng)
            for time in times:
                chosen = masks(torch.rand((1,len(ids)), generator=rng), .999*time)
                values.append(record_loss(model,tokens,mask_id=mask_id,selected=chosen,time=time[None]).item())
    result = sum(values)/len(values)
    if not torch.isfinite(torch.tensor(result)):
        raise RuntimeError("Nonfinite evaluation loss")
    return result


def run(config, method, device, data_dir, out, resume=False, stop_after=None, evaluate_test=False):
    family, private, defaults_k, correlated, multiplier = METHODS[method]
    k = config.get("mask_count", defaults_k) if family == "mdlm" else 1
    if family == "mdlm" and private and (type(k) is not int or k != defaults_k):
        raise ValueError(f"{method}: mask_count={k!r}, expected {defaults_k}")
    steps, seed = config["steps"], config["seed"]
    model, tokenizer, named, mask_id = setup_model(device, config, family)
    splits = load_splits(tokenizer,data_dir,config["sequence_length"],config["counts"],config.get("data_seed",seed))
    population = splits["train"]
    if config.get("warm_up_steps"):
        if mask_id is None:
            raise ValueError("Public warm-up currently supported for MDLM")
        warm_up(model,named,splits["calibration"],mask_id,device,config["warm_up_steps"],seed+110)
    params = tuple(named.values())
    assert all(not p.requires_grad for n,p in model.named_parameters() if n not in named)
    base_q = config["sampling_rate"] if "sampling_rate" in config else config["expected_batch_size"]/len(population)
    q = base_q * multiplier
    expected_batch = q * len(population)
    if not 0 < q <= 1:
        raise ValueError("Expected batch exceeds the public population size")
    sigma = None
    if private:
        sigma = (calibrated_noise(config["target_epsilon"],config["delta"],q,steps)
                 if config.get("target_epsilon") is not None else config["noise_multiplier"])
        if sigma <= 0 or config["clip"] <= 0:
            raise ValueError("Positive noise and clipping parameters required")
    if method == "mdlm_dp_compute" and config.get("target_epsilon") is None:
        raise ValueError("Compute-matched run requires target_epsilon recalibration")
    optimizer = {"sgd": torch.optim.SGD, "adamw":torch.optim.AdamW}[config["optimizer"]](
        params, lr=config.get("gpt2_lr",config["lr"]) if family=="gpt2" else config["lr"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda i: max(0.,1-i/steps) if config.get("schedule") == "linear" else 1.)
    accountant = RDPAccountant()
    sampler = torch.Generator().manual_seed(seed+1)
    noise = torch.Generator().manual_seed(seed+2)
    adapter_hash = adapter_digest(named)
    config_identity = dict(config=config,method=method,sampling_rate=q,device=str(device),
                           adapter_sha256=adapter_hash,
                           model=CHECKPOINT if family=="mdlm" else TOKENIZER,
                           revision=REVISION if family=="mdlm" else TOKENIZER_REVISION,
                           data_sha256=hashlib.sha256(json.dumps(splits).encode()).hexdigest())
    history, completed, elapsed = [],0,0.
    update_seconds, validation_seconds = 0.,0.
    gpu_model = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    training_gpu_models = []
    checkpoint = out/"checkpoint.pt"
    report = out/"training.json"
    if resume:
        state = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if state["identity"] != config_identity:
            raise ValueError("Checkpoint configuration or input differs")
        with torch.no_grad():
            for name,p in named.items():
                p.copy_(state["adapters"][name])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        accountant.load_state_dict({**accountant.state_dict(), "history":state["accountant_history"]})
        sampler.set_state(state["sampler"])
        noise.set_state(state["noise"])
        history,completed,elapsed = state["history"],state["completed"],state["elapsed"]
        update_seconds = state.get("update_seconds")
        validation_seconds = state.get("validation_seconds")
        training_gpu_models = state.get(
            "training_gpu_models", [None] if completed and device.type == "cuda" else []
        )
    else:
        out.mkdir(parents=True,exist_ok=False)
    zero = torch.zeros(sum(p.numel() for p in params),device=device)
    frozen = {n:p._version for n,p in model.named_parameters() if not p.requires_grad}
    end_step = steps if stop_after is None else min(stop_after, steps)
    if completed < end_step and gpu_model is not None and gpu_model not in training_gpu_models:
        training_gpu_models.append(gpu_model)
    start = perf_counter()
    if not history:
        row = dict(step=0,sampled_records=0,clipped_records=0 if private else None,
                   gradient_evaluations=0,loss=None,
                   validation_loss=evaluate(model,splits["validation"],mask_id,device,config["eval_draws"],seed+90))
        synchronize(device)
        validation_seconds = perf_counter()-start
        history.append(row)
        print(method,row,flush=True)
    updates_started = perf_counter()
    for step in range(completed,end_step):
        selected = poisson_indices(len(population),q,sampler)
        gradients, losses = [],[]
        for i in selected:
            rng = torch.Generator().manual_seed(seed + 100_003*(step+1) + i)
            t = .001 + .999 * torch.rand(1,generator=rng)
            mask = masks(torch.rand((k,config["sequence_length"]),generator=rng),.999*t,correlated)
            tokens = torch.tensor([population[i]],device=device)
            loss = record_loss(model,tokens,mask_id=mask_id,selected=mask,time=t)
            grad = flat_gradient(loss,params)
            if not torch.isfinite(grad).all() or not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training value on update {step+1}")
            losses.append(loss.item())
            gradients.append(grad)
        if private:
            update, clipped = private_update(gradients,zero,config["clip"],sigma,expected_batch,noise)
        else:
            update = torch.stack(gradients).mean(0) if gradients else zero
            clipped = None
        for p,g in zip(params,update.split([p.numel() for p in params])):
            p.grad = g.reshape_as(p)
        optimizer.step()
        schedule.step()
        if private:
            account(accountant,sigma,q)
        row = dict(step=step+1,sampled_records=len(selected),clipped_records=clipped,
                   gradient_evaluations=k*len(selected) if mask_id is not None else len(selected),
                   loss=sum(losses)/len(losses) if losses else None)
        if (step+1) % config["eval_every"] == 0 or step+1==steps:
            synchronize(device)
            validation_started = perf_counter()
            if update_seconds is not None:
                update_seconds += validation_started-updates_started
            row["validation_loss"] = evaluate(model,splits["validation"],mask_id,device,config["eval_draws"],seed+90)
            synchronize(device)
            updates_started = perf_counter()
            if validation_seconds is not None:
                validation_seconds += updates_started-validation_started
        history.append(row)
        print(method,row,flush=True)
        if (step+1) % config["checkpoint_every"] == 0 or step+1==end_step:
            synchronize(device)
            if update_seconds is not None:
                update_seconds += perf_counter()-updates_started
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(identity=config_identity,adapters={n:p.detach().cpu() for n,p in named.items()},
                            optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                            accountant_history=accountant.history, sampler=sampler.get_state(), noise=noise.get_state(),
                            training_gpu_models=training_gpu_models,
                            update_seconds=update_seconds,validation_seconds=validation_seconds,
                            history=history,completed=step+1,elapsed=elapsed+perf_counter()-start),temp)
            temp.replace(checkpoint)
            updates_started = perf_counter()
    synchronize(device)
    assert all(p._version==frozen[n] and p.grad is None for n,p in model.named_parameters() if n in frozen)
    if end_step < steps:
        return None
    training_seconds = elapsed
    if completed < steps:
        training_seconds += perf_counter()-start
    elif report.exists():
        try:
            previous = json.loads(report.read_text())
        except json.JSONDecodeError:
            previous = {}
        if previous.get("identity") == config_identity:
            training_seconds = previous.get("training_seconds", elapsed)
    held_out = (evaluate(model,splits["test"],mask_id,device,config["eval_draws"],seed+91)
                if evaluate_test or config.get("evaluate_test", True) else None)
    result = dict(method=method,identity=config_identity,private_mechanism=private,training_seconds=training_seconds,
                  update_seconds=update_seconds,validation_seconds=validation_seconds,
                  training_gpu_models=training_gpu_models,
                  test_gpu_model=gpu_model if held_out is not None else None,
                  parameter_count=zero.numel(),adapter_changed=adapter_digest(named) != adapter_hash,
                  held_out_loss=held_out,
                  mask_count=k,sample_rate=q,expected_batch_size=expected_batch,noise_multiplier=sigma,delta=config["delta"],
                  epsilon=float(accountant.get_epsilon(config["delta"])) if private else None,
                  accounted_updates=len(accountant) and sum(x[2] for x in accountant.history) if private else 0,
                  history=history,gradient_evaluations=sum(row["gradient_evaluations"] for row in history))
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--method",choices=METHODS,required=True)
    parser.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--stop-after",type=int)
    parser.add_argument("--evaluate-test",action="store_true")
    args=parser.parse_args()
    run(json.loads(args.config.read_text()),args.method,device_for(args.device),args.data,args.out,args.resume,args.stop_after,args.evaluate_test)
