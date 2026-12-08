"""Render scientific summaries from completed run files."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def training(files,out,select_validation=False):
    runs = [json.loads(p.read_text()) for p in files]
    def comparison(r):
        return (r["method"].split("_")[0],r["identity"]["data_sha256"],
                r["identity"]["config"]["seed"],r["identity"]["config"]["steps"],
                r["identity"]["config"]["eval_draws"],r["identity"]["device"],
                r["identity"].get("adapter_sha256"))
    def validation(r):
        return next(s["validation_loss"] for s in reversed(r["history"]) if "validation_loss" in s)

    if select_validation:
        groups = {}
        for file, r in zip(files, runs):
            key = comparison(r), r["method"], r["identity"]["config"].get("target_epsilon"), r["delta"]
            if key not in groups or validation(r) < validation(groups[key][1]):
                groups[key] = file, r
        table(out/"selected.csv", [dict(file=str(file),method=r["method"],validation_loss=validation(r),
                                        clip=r["identity"]["config"]["clip"]) for file,r in groups.values()])
        runs = [r for _,r in groups.values()]
    baselines={}
    for r in runs:
        if not r["private_mechanism"]:
            if comparison(r) in baselines:
                raise ValueError("Supply a single non-private control per model and evaluation protocol")
            baselines[comparison(r)]=r["held_out_loss"]
    rows=[]
    fig,ax=plt.subplots(layout="constrained")
    for r in runs:
        baseline=baselines.get(comparison(r))
        rows.append({k:r[k] for k in ("method","held_out_loss","epsilon","delta","noise_multiplier","sample_rate",
                                      "gradient_evaluations","training_seconds")} |
                    dict(clip=r["identity"]["config"]["clip"],dp_gap=r["held_out_loss"]-baseline
                         if r["private_mechanism"] and baseline is not None and r["held_out_loss"] is not None else None))
        curve=[(step["step"],step["validation_loss"]) for step in r["history"] if "validation_loss" in step]
        if curve:
            ax.plot(*zip(*curve),marker="o",label=f"{r['method']} C={r['identity']['config']['clip']}")
    ax.set(xlabel="Optimizer updates",ylabel="Public validation loss")
    ax.legend(fontsize=7)
    fig.savefig(out/"training.pdf")
    plt.close(fig)
    table(out/"training.csv",rows)


def clipping(file,out):
    data=json.loads(file.read_text())
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    thresholds=sorted(data["thresholds"].items(),key=lambda t:t[1])
    if not thresholds:
        raise ValueError("Clipping figure requires finite thresholds")
    for ax,metric in zip(axes,("mse","estimator_bias")):
        for method in data["summary"][thresholds[0][0]][metric]:
            if method.startswith("leave_one_"):
                continue
            estimates=[data["summary"][label][metric][method] for label,_ in thresholds]
            means,lower,upper=zip(*estimates)
            x=[v for _,v in thresholds]
            ax.errorbar(x,means,yerr=[[max(0,m-l) for m,l in zip(means,lower)],
                                     [max(0,h-m) for h,m in zip(upper,means)]],marker="o",label=method)
        ax.set(xscale="log",xlabel="Clipping threshold",ylabel=metric)
    for label,stats in data["summary"].items():
        for metric,methods in stats.items():
            for method,values in methods.items():
                if not method.startswith("leave_one_"):
                    rows.append(dict(threshold=label,absolute=data["thresholds"].get(label),
                                     metric=metric,method=method,mean=values[0],low=values[1],high=values[2]))
    axes[0].legend(fontsize=7)
    fig.savefig(out/"clipping.pdf")
    plt.close(fig)
    table(out/"clipping.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--training",type=Path,nargs="+")
    group.add_argument("--clipping",type=Path)
    parser.add_argument("--select-validation",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.training:
        training(args.training,args.out,args.select_validation)
    else:
        clipping(args.clipping,args.out)
