"""Run conditional gradient estimation, clipping analysis, or both."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data import load_splits
from src.science import (adapter_digest, clipping_metrics, device_for, flat_gradient, masks, paired_interval,
                         record_loss, variance_terms)
from src.setup import setup_model, warm_up

METHODS = ("single", "independent", "correlated")


def references(vector, tokens, time, draws, seed):
    """Independent streams, with prefix distances and float64 accumulation."""
    means = []
    checkpoints = sorted({max(1,draws//4),max(1,draws//2),draws})
    for index in range(2):
        rng = torch.Generator().manual_seed(seed+100_000*(index+1))
        total = 0
        snapshots = []
        for n in range(1,draws+1):
            selected = masks(torch.rand((1,tokens.shape[-1]),generator=rng),.999*time)
            total = total + vector(tokens,selected,time)
            if n in checkpoints:
                snapshots.append(total/n)
        means.append(snapshots)
    pooled = (means[0][-1]+means[1][-1])/2
    norm = max(np.linalg.norm(pooled),1e-30)
    return pooled, {n:float(np.linalg.norm(a-b)/norm)
                    for n,a,b in zip(checkpoints,*means)}


def estimates(vector,tokens,time,k,repeats,seed,strategies):
    rng = torch.Generator().manual_seed(seed)
    probability = .999*time.item()
    values = {method:[] for method in strategies}
    mask_draws = {method:[] for method in strategies}
    for _ in range(repeats):
        uniform = torch.rand((k,tokens.shape[-1]),generator=rng)
        independent = masks(uniform,probability)
        correlated = masks(uniform,probability,True) if "correlated" in strategies else None
        draws = {"single": independent[:1],"independent":independent,"correlated":correlated}
        memo = {}
        for method in strategies:
            selected = draws[method]
            gradients = []
            for mask in selected:
                key = mask.numpy().tobytes()
                if key not in memo:
                    memo[key] = vector(tokens,mask[None],time)
                gradients.append(memo[key])
            values[method].append(gradients)
            mask_draws[method].append(selected.numpy())
    return {m:np.asarray(v) for m,v in values.items()}, {m:np.asarray(v,dtype=float) for m,v in mask_draws.items()}


def part1(draws,mask_draws,reference):
    result = {}
    ref_norm = max(np.linalg.norm(reference),1e-30)
    for method,vectors in draws.items():
        estimate = vectors.mean(axis=1)
        norms = np.linalg.norm(estimate,axis=1)
        metrics = variance_terms(vectors)
        stats = variance_terms(mask_draws[method])
        result[method] = dict(relative_l2=float(np.mean(np.linalg.norm(estimate-reference,axis=1))/ref_norm),
                              cosine=float(np.mean(np.sum(estimate*reference,axis=-1)/
                                                   np.maximum(norms*ref_norm,1e-30))),
                              variance=metrics["mean_variance"],norms=norms.tolist(),
                              marginal_mask_probability=float(mask_draws[method].mean()),
                              mask_covariance=(stats["within_pair_covariance"]/mask_draws[method].shape[-1]
                                               if stats["within_pair_covariance"] is not None else None),
                              variance_decomposition=metrics)
    return result


def aggregate(records, get_metrics, keys):
    out = {}
    methods = list(get_metrics(records[0]))
    for key in keys:
        sample = {m:np.asarray([get_metrics(r)[m][key] for r in records]) for m in methods}
        out[key] = {m:paired_interval(v) for m,v in sample.items()}
        if "independent" in sample and "correlated" in sample:
            delta = sample["correlated"]-sample["independent"]
            out[key]["correlated_minus_independent"] = paired_interval(delta)
            if len(delta)>1:
                out[key]["leave_one_record_out"] = ((delta.sum()-delta)/(len(delta)-1)).tolist()
            groups=np.asarray([r["document_group"] for r in records])
            if len(set(groups))>1:
                out[key]["leave_one_document_out"] = {
                    str(group):float(delta[groups!=group].mean()) for group in sorted(set(groups))}
    return out


def run(config,part,device,data_dir,out):
    if config["repeats"]<2 or config["reference_draws"]<1 or config["k"]<1:
        raise ValueError("Requires at least two repeats, a reference draw, and one mask")
    if not all(0<t<=1 for t in config["timesteps"]):
        raise ValueError("Timesteps must be in (0, 1]")
    out.mkdir(parents=True,exist_ok=False)
    model, tokenizer, named, mask_id = setup_model(device,config)
    counts={"test":config["records"], **({"calibration":config["calibration_records"]}
                                       if config.get("warm_up_steps") else {})}
    data, groups=load_splits(tokenizer,data_dir,config["sequence_length"],counts,config["seed"],with_groups=True)
    if config.get("warm_up_steps"):
        warm_up(model,named,data["calibration"],mask_id,device,config["warm_up_steps"],config["seed"]+70)
    params=tuple(named.values())

    def vector(tokens,selected,time):
        loss=record_loss(model,tokens,mask_id=mask_id,selected=selected,time=time)
        grad=flat_gradient(loss,params).cpu().numpy().astype(np.float64)
        if not np.isfinite(grad).all():
            raise RuntimeError("Nonfinite gradient")
        return grad

    blocks=[torch.tensor([ids],device=device) for ids in data["test"]]
    strategies=config.get("strategies",METHODS)
    state=adapter_digest(named)
    for t in config["timesteps"]:
        time = torch.tensor([t])
        seed = config["seed"]
        refs=[references(vector,tokens,time,config["reference_draws"],seed+i) for i,tokens in enumerate(blocks)]
        anchor=float(np.median([np.linalg.norm(ref) for ref,_ in refs]))
        thresholds={str(c):c for c in config.get("absolute_thresholds",[])}
        thresholds.update({f"{c}x":c*anchor for c in config.get("multipliers",[])})
        cutoffs={**thresholds,"unclipped":float("inf")}
        rows=[]
        for index,(tokens,(ref,convergence)) in enumerate(zip(blocks,refs)):
            draws,mask_draws=estimates(vector,tokens,time,config["k"],config["repeats"],seed+index,strategies)
            row=dict(record=index,document_group=groups["test"][index],reference_norm=float(np.linalg.norm(ref)),split_reference_distance=convergence)
            if part in ("1","both"):
                row["part1"]=part1(draws,mask_draws,ref)
            if part in ("2","both"):
                row["part2"]={label:{m:clipping_metrics(v.mean(axis=1),ref,c) for m,v in draws.items()}
                              for label,c in cutoffs.items()}
            rows.append(row)
        meta=dict(config=config,time=t,mask_probability=.999*t,thresholds=thresholds,adapter_sha256=state,
                  data_sha256=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
                  intervals="Pointwise paired record bootstrap conditional on estimated references")
        for number in ("1","2"):
            if part not in (number,"both"):
                continue
            if number=="1":
                summary=aggregate(rows,lambda r:r["part1"],("relative_l2","cosine","variance"))
            else:
                summary={label:aggregate(rows,lambda r:r["part2"][label],
                             ("mse","total_bias","estimator_bias","shared_bias","rate")) for label in cutoffs}
            dest=out/f"part{number}"
            dest.mkdir(exist_ok=True)
            shared=("record","document_group","reference_norm","split_reference_distance",f"part{number}")
            payload=dict(**meta,summary=summary,records=[{k:r[k] for k in shared} for r in rows])
            (dest/f"t-{t:g}.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--part",choices=("1","2","both"),default="both")
    parser.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(json.loads(args.config.read_text()),args.part,device_for(args.device),args.data,args.out)
