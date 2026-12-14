"""Run conditional gradient estimation, clipping analysis, or both."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.data import load_splits
from src.science import (adapter_digest, clipped_difference_squared, clipping_metrics_from_statistics,
                         clipping_statistics, device_for, flat_gradient, masks, paired_interval, record_loss,
                         variance_terms)
from src.setup import setup_model, warm_up

METHODS = ("single", "independent", "correlated")


def references(vector, tokens, time, draws, seed):
    """Two independent stream means with float64 accumulation.

    Returns the full stream means, their relative distance at each prefix, the
    prefix means themselves, and the norm of every single-mask gradient drawn.
    """
    means, norms = [], []
    checkpoints = sorted({max(1,draws//4),max(1,draws//2),draws})
    for index in range(2):
        rng = torch.Generator().manual_seed(seed+100_000*(index+1))
        total = 0
        snapshots = []
        for n in range(1,draws+1):
            selected = masks(torch.rand((1,tokens.shape[-1]),generator=rng),.999*time)
            gradient = vector(tokens,selected,time)
            norms.append(np.linalg.norm(gradient))
            total = total + gradient
            if n in checkpoints:
                snapshots.append(total/n)
        means.append(snapshots)
    halves = (means[0][-1],means[1][-1])
    norm = max(np.linalg.norm(pooled_reference(halves)),1e-30)
    distances = {n:float(np.linalg.norm(a-b)/norm) for n,a,b in zip(checkpoints,*means)}
    return halves, distances, dict(zip(checkpoints,zip(*means))), np.asarray(norms).reshape(2,draws)


def pooled_reference(halves):
    return (halves[0]+halves[1])/2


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
    data, groups=load_splits(tokenizer,data_dir,config["sequence_length"],counts,
                             config.get("data_seed",config["seed"]),with_groups=True)
    if config.get("warm_up_steps"):
        warm_up(model,named,data["calibration"],mask_id,device,config["warm_up_steps"],config["seed"]+70)
    params=tuple(named.values())
    # The analysed adapter, loadable through the initial_adapter setting.
    torch.save({name:value.detach().cpu() for name,value in named.items()},out/"adapter.pt")

    def vector(tokens,selected,time):
        loss=record_loss(model,tokens,mask_id=mask_id,selected=selected,time=time)
        grad=flat_gradient(loss,params).cpu().numpy().astype(np.float64)
        if not np.isfinite(grad).all():
            raise RuntimeError("Nonfinite gradient")
        return grad

    started=perf_counter()
    def progress(message):
        print(f"[{perf_counter()-started:6.0f}s] {message}",flush=True)

    blocks=[torch.tensor([ids],device=device) for ids in data["test"]]
    strategies=config.get("strategies",METHODS)
    state=adapter_digest(named)
    for t in config["timesteps"]:
        time = torch.tensor([t])
        seed = config["seed"]
        refs=[]
        for i,tokens in enumerate(blocks):
            refs.append(references(vector,tokens,time,config["reference_draws"],seed+i))
            progress(f"t={t:g} reference {i+1}/{len(blocks)}")
        anchor=float(np.median([np.linalg.norm(pooled_reference(ref[0])) for ref in refs]))
        thresholds={str(c):c for c in config.get("absolute_thresholds",[])}
        thresholds.update({f"{c}x":c*anchor for c in config.get("multipliers",[])})
        cutoffs={**thresholds,"unclipped":float("inf")}
        rows,saved=[],[]
        for index,(tokens,(halves,convergence,prefixes,draw_norms)) in enumerate(zip(blocks,refs)):
            ref=pooled_reference(halves)
            draws,mask_draws=estimates(vector,tokens,time,config["k"],config["repeats"],seed+index,strategies)
            row=dict(record=index,document_group=groups["test"][index],reference_norm=float(np.linalg.norm(ref)),split_reference_distance=convergence)
            if part in ("1","both"):
                row["part1"]=part1(draws,mask_draws,ref)
            if part in ("2","both"):
                means={m:v.mean(axis=1) for m,v in draws.items()}
                statistics={m:clipping_statistics(v,halves) for m,v in means.items()}
                row["part2"]={label:{m:clipping_metrics_from_statistics(x,c) for m,x in statistics.items()}
                              for label,c in cutoffs.items()}
                arrays=dict(references=next(iter(statistics.values()))["references"],
                            prefix_references=np.array([[a@a,b@b,a@b] for a,b in prefixes.values()]),
                            reference_draw_norms=draw_norms.astype(np.float32))
                for m,x in statistics.items():
                    arrays.update({f"{m}_{key}":x[key] for key in ("gram","first","second")})
                    arrays[f"{m}_prefix_first"]=np.stack([means[m]@a for a,_ in prefixes.values()])
                    arrays[f"{m}_prefix_second"]=np.stack([means[m]@b for _,b in prefixes.values()])
                if "independent" in means and "correlated" in means:
                    cross=means["independent"]@means["correlated"].T
                    arrays["independent_correlated_cross"]=cross
                    row["paired"]={label:clipped_difference_squared(
                        statistics["independent"]["gram"],statistics["correlated"]["gram"],cross,c)
                        for label,c in cutoffs.items()}
                saved.append(arrays)
            rows.append(row)
            progress(f"t={t:g} estimates {index+1}/{len(blocks)}")
        meta=dict(config=config,time=t,mask_probability=.999*t,thresholds=thresholds,adapter_sha256=state,
                  data_sha256=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
                  intervals="Pointwise paired record bootstrap conditional on estimated references",
                  squared_bias="Inner products between distinct repeats and between the two reference streams; "
                               "unbiased, so values can be negative. noise_floor is the removed tr(Cov)/R term")
        for number in ("1","2"):
            if part not in (number,"both"):
                continue
            if number=="1":
                summary=aggregate(rows,lambda r:r["part1"],("relative_l2","cosine","variance"))
            else:
                summary={label:aggregate(rows,lambda r:r["part2"][label],
                             ("mse","total_bias_squared","estimator_bias_squared","shared_bias_squared",
                              "cross_term","noise_floor","signal_squared","variance","rate"))
                         for label in cutoffs}
                if "paired" in rows[0]:
                    for label in cutoffs:
                        summary[label]["expected_difference_squared"]={
                            "correlated_vs_independent":paired_interval([r["paired"][label] for r in rows])}
            dest=out/f"part{number}"
            dest.mkdir(exist_ok=True)
            shared=("record","document_group","reference_norm","split_reference_distance",f"part{number}",
                    *(("paired",) if number=="2" and "paired" in rows[0] else ()))
            payload=dict(**meta,summary=summary,records=[{k:r[k] for k in shared} for r in rows])
            if number=="2":
                # Sufficient statistics for every clipping metric, so thresholds can be changed offline.
                payload["statistics"]=f"t-{t:g}.npz: per record, <method>_gram is the R x R Gram matrix of the "\
                    "estimates, <method>_first and <method>_second their products with the two reference "\
                    "streams, and references holds <first,first>, <second,second>, <first,second>. The "\
                    "prefix_ arrays repeat the reference products for stream means over the first "\
                    "prefix_draws draws. independent_correlated_cross[r, s] is <independent_r, correlated_s>. "\
                    "reference_draw_norms holds the norm of every single-mask reference gradient by stream"
                np.savez_compressed(dest/f"t-{t:g}.npz",prefix_draws=np.array(list(refs[0][2])),
                                    **{key:np.stack([x[key] for x in saved]) for key in saved[0]})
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
