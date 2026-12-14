"""Check fixed-mask objective, serial gradients, and backend agreement."""
import argparse
import json
from pathlib import Path
import torch

from src.data import load_splits
from src.model import subs_loss
from src.science import device_for, flat_gradient, masks, record_loss
from src.setup import setup_model


def check(config,data_dir,out,devices):
    model,tokenizer,named,mask_id=setup_model(torch.device("cpu"),config)
    records=load_splits(tokenizer,data_dir,config["sequence_length"],{"test":1},config.get("data_seed",config["seed"]))
    tokens=torch.tensor(records["test"])
    rng=torch.Generator().manual_seed(config["seed"])
    time=torch.tensor([.5])
    selected=masks(torch.rand((4,tokens.shape[-1]),generator=rng),.999*time,True)
    state = {n:p.detach().cpu().clone() for n,p in named.items()}
    reference, summary=None,{}
    for name in devices:
        device=device_for(name)
        if name != "cpu":
            model, _, named, _ = setup_model(device,config)
        with torch.no_grad():
            for n,p in named.items():
                p.copy_(state[n])
        params=tuple(named.values())
        input_ids=tokens.to(device)
        loss=record_loss(model,input_ids,mask_id=mask_id,selected=selected,time=time)
        joint=flat_gradient(loss,params).cpu()
        serial=torch.stack([flat_gradient(record_loss(model,input_ids,mask_id=mask_id,selected=m[None],time=time),params)
                            for m in selected]).mean(0).cpu()
        t=time.to(device)
        selected_one=selected[:1].to(device)
        actual,_,logits,_=subs_loss(model,input_ids,mask_id,selected_one,t)
        independent=(-torch.log_softmax(logits[...,:mask_id].cpu().double(),-1)
                     .gather(-1,tokens.unsqueeze(-1)).squeeze(-1)*selected[:1]).mean()/time.double()
        torch.testing.assert_close(actual.detach().cpu().double(),independent.squeeze().detach(),rtol=1e-5,atol=1e-6)
        rel=float((joint-serial).norm()/serial.norm())
        if rel>1e-3:
            raise RuntimeError(f"Batch and serial mismatch on {name}: {rel}")
        snapshot=(actual.detach().cpu(),logits.detach().cpu(),joint)
        if reference is None:
            reference=snapshot
        relative=float((joint-reference[2]).norm()/reference[2].norm())
        summary[name]=dict(loss=actual.item(),gradient_norm=joint.norm().item(),
                           relative_gradient_l2_to_first_backend=relative,
                           logits_max_abs_difference_to_first_backend=float((snapshot[1]-reference[1]).abs().max()),
                           serial_relative_l2=rel,
                           strict_elementwise_gradient_agreement=bool(torch.allclose(joint,reference[2],rtol=.001,atol=1e-5)))
    out.mkdir(parents=True,exist_ok=False)
    (out/"backend.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--devices",nargs="+",choices=("cpu","mps","cuda"),default=["cpu"])
    args=parser.parse_args()
    check(json.loads(args.config.read_text()),args.data,args.out,args.devices)
