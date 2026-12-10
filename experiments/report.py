"""Render scientific summaries from completed run files."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.science import median_interval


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
    labels={"mse":"Clipped-reference squared error",
            "estimator_bias_squared":"Estimator-dependent squared bias"}
    for ax,metric in zip(axes,labels):
        for method in data["summary"][thresholds[0][0]][metric]:
            if method.startswith("leave_one_"):
                continue
            estimates=[data["summary"][label][metric][method] for label,_ in thresholds]
            means,lower,upper=zip(*estimates)
            x=[v for _,v in thresholds]
            ax.errorbar(x,means,yerr=[[max(0,m-l) for m,l in zip(means,lower)],
                                     [max(0,h-m) for h,m in zip(upper,means)]],marker="o",label=method)
        ax.set(xscale="log",xlabel="Clipping threshold",ylabel=labels[metric])
    axes[1].axhline(0,color="gray",linewidth=.8)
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


def estimation(run,out):
    """Part 1 table with record-robust contrasts, and the tail of single-mask gradient norms."""
    rows,tails=[],[]
    fig,ax=plt.subplots(layout="constrained")
    for file in sorted((run/"part1").glob("t-*.json"),key=lambda p:float(p.stem[2:])):
        data=json.loads(file.read_text())
        time,records=data["time"],data["records"]
        methods=list(records[0]["part1"])
        def add(metric,method,statistic,value,low=None,high=None):
            rows.append(dict(time=time,metric=metric,method=method,statistic=statistic,value=value,low=low,high=high))
        for metric,values in data["summary"].items():
            for method,interval in values.items():
                if not method.startswith("leave_one_"):
                    add(metric,method,"mean",*interval)
        variance={m:np.array([r["part1"][m]["variance"] for r in records]) for m in methods}
        for numerator,denominator in (("correlated","independent"),("independent","single")):
            if numerator in variance and denominator in variance:
                ratio=variance[numerator]/variance[denominator]
                add("variance_ratio",f"{numerator}/{denominator}","median",*median_interval(ratio))
                add("variance_ratio",f"{numerator}/{denominator}","fraction_below_one",float((ratio<1).mean()))
        for method in methods:
            terms=[r["part1"][method]["variance_decomposition"] for r in records]
            if terms[0]["within_pair_covariance"] is not None:
                correlation=[x["within_pair_covariance"]/np.mean(x["marginal_variances"]) for x in terms]
                add("within_pair_gradient_correlation",method,"median",*median_interval(correlation))
        for draws in records[0]["split_reference_distance"]:
            distance=np.array([r["split_reference_distance"][draws] for r in records])
            add("split_reference_distance",f"{draws} draws","median",float(np.median(distance)))
            add("split_reference_distance",f"{draws} draws","fraction_above_0.5",float((distance>.5).mean()))
            add("split_reference_distance",f"{draws} draws","fraction_above_1",float((distance>1).mean()))
        statistics=run/"part2"/file.with_suffix(".npz").name
        arrays=np.load(statistics) if statistics.exists() else None
        if arrays is not None and "reference_draw_norms" in arrays.files:
            norms,source=arrays["reference_draw_norms"].reshape(len(records),-1).astype(float),"reference draws"
        elif "single" in methods:
            norms,source=np.array([r["part1"]["single"]["norms"] for r in records]),"single-mask estimates"
        else:
            continue
        # Norms relative to each record's median, pooled over records.
        ordered=np.sort((norms/np.median(norms,axis=1,keepdims=True)).ravel())[::-1]
        count=len(ordered)
        top=max(2,count//100)
        tails.append(dict(time=time,source=source,draws=count,
                          **{f"quantile_{q}":float(np.quantile(ordered,q)) for q in (.5,.9,.99,.999,.9999)},
                          maximum=float(ordered[0]),
                          squared_norm_share_of_top_thousandth=float(
                              np.square(ordered[:max(1,count//1000)]).sum()/np.square(ordered).sum()),
                          hill_tail_index_of_top_hundredth=float(top/np.log(ordered[:top]/ordered[top]).sum())))
        ax.loglog(ordered,(np.arange(count)+1)/count,label=f"t={time:g}")
    ax.set(xlabel="Single-mask gradient norm / record median",ylabel="Fraction of draws at least this large")
    ax.legend(fontsize=7)
    fig.savefig(out/"tails.pdf")
    plt.close(fig)
    table(out/"estimation.csv",rows)
    table(out/"tails.csv",tails)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--training",type=Path,nargs="+")
    group.add_argument("--clipping",type=Path)
    group.add_argument("--estimation",type=Path,help="analysis output directory holding part1/")
    parser.add_argument("--select-validation",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.training:
        training(args.training,args.out,args.select_validation)
    elif args.estimation:
        estimation(args.estimation,args.out)
    else:
        clipping(args.clipping,args.out)
