"""Evaluation only. Use the validation winner without changing its weights on disk."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.models.factory import build_model
from src.evaluation.metrics import evaluate_checkpoint, profile_model_complexity, benchmark_latency
from src.engine.epoch_checkpoint import save_torch, save_json


def convert(ck, target):
    model = build_model(ck["model_name"], **ck["model_kwargs"]).eval()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    fused = copy.deepcopy(model).eval().switch_to_deploy()
    probe = torch.randn((2,3,224,224), generator=torch.Generator().manual_seed(ck["seed"]))
    with torch.no_grad():
        pre, post = model(probe), fused(probe)
        err = (pre - post).abs().max().item()
        if not err < 1e-5:
            raise ValueError(f"RepMSDW equivalence failed, max logit error {err}")
        torch.testing.assert_close(model.extract_features(probe), fused.extract_features(probe),
                                   atol=1e-5, rtol=1e-5)
    if target is not None:
        save_torch(target, dict(ck, deploy=True, deploy_max_abs_diff=err,
                               model_state_dict=fused.state_dict()))
        from src.evaluation.metrics import load_model_from_checkpoint
        reloaded,_ = load_model_from_checkpoint(target, device="cpu")
        with torch.no_grad():
            torch.testing.assert_close(reloaded(probe), post, rtol=0, atol=0)
    return model, fused, err


def evaluate_deploy(directory, loaders, original):
    """Compute T4 metrics for the fused model on the exact same ordered loaders."""
    ck = torch.load(directory/"best.pth",weights_only=True,map_location="cpu")
    out = directory.parent/"handoff"/"deploy"
    out.mkdir(parents=True,exist_ok=True)
    base = f"{ck['model_name']}_seed{ck['seed']}"
    path = out/f"{base}_deploy.pth"
    _,_,err = convert(ck,path)
    report = evaluate_checkpoint(str(path), loaders, device="cuda")
    report["macs_g"] = report.pop("flops_g")
    report.update(checkpoint_path="deploy/"+path.name, recipe=ck["recipe"], deploy=True,
                  deploy_max_abs_diff=err, latency_batch_size=1, evaluation_device=torch.cuda.get_device_name(0),
                  gpu_warmup=100, gpu_runs=300, units="percent, latency in ms per image")
    for name, split in report["splits"].items():
        ref = original["splits"][name]
        if not np.array_equal(ref["labels"],split["labels"]):
            raise ValueError(f"Different sample order on {name}")
        split["changed_predictions"] = int(np.count_nonzero(ref["preds"]!=split["preds"]))
        split["max_abs_logit_delta"] = float(np.max(np.abs(ref["logits"]-split["logits"])))
        for field in ("labels", "preds", "logits", "embeddings"):
            split.pop(field,None)
        for key,value in list(split.items()):
            if isinstance(value,np.ndarray):
                split[key]=value.tolist()
    save_json(out/f"{base}_deploy.json",report)
    print("Deploy",base,"ms",report["gpu_latency_ms"],"probe",err,
          "changed", {k:v["changed_predictions"] for k,v in report["splits"].items()},flush=True)


def compare_v8_hardware(folder):
    """Remeasure V8 on the current T4 only after V9 weights and scores are locked."""
    import tempfile, urllib.request, time
    manifest=json.loads((Path(__file__).parent/"v8_sha.json").read_bytes())
    results=[]
    for seed in (42,123,2026):
        name=f"mobilevit_s_v8_seed{seed}_best.pth"
        url="https://raw.githubusercontent.com/lemonsodacute/mobilevit_s_steel_results/25ce782fbf45e84670228b34bb3a89fee6b11af9/experiments/v8_clean/results/checkpoints/"+name
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/name
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=35) as response:
                        p.write_bytes(response.read())
                    if hashlib.sha256(p.read_bytes()).hexdigest()!=manifest[name]:
                        raise ValueError("V8 checkpoint digest mismatch")
                    break
                except Exception:
                    if attempt==2: raise
                    time.sleep(2)
            ck=torch.load(p,weights_only=True,map_location="cpu")
        if ck["model_name"]!="mobilevit_s_v8" or ck["seed"]!=seed: raise ValueError(name)
        a,b,err=convert(ck,None)
        for deploy,model in [(False,a),(True,b)]:
            params,macs=profile_model_complexity(model)
            latency=benchmark_latency(model)
            row=dict(model=ck["model_name"],seed=seed,deploy=deploy,probe=err,
                     gpu=torch.cuda.get_device_name(0),params_m=params,macs_g=macs,
                     batch_size=1,warmup=100,runs=300,sha256=manifest[name],**latency)
            print("V8 remeasure",row,flush=True)
            results.append(row)
            save_json(folder/"v8_hardware.json",results)


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    compare_v8_hardware(Path(sys.argv[1]))
