"""Evaluate V4 on Enriched, locking one rule using validation before test inference."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import csv
import hashlib
import io
import json
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import timm
from sklearn.metrics import confusion_matrix, f1_score

SEEDS = (42, 123, 2026)
REV = "89ef48441d59de203de52c3a16382bffabc85744"
BASE = f"https://raw.githubusercontent.com/lemonsodacute/vision-attention-ml/{REV}/"
ROI = "https://github.com/codebypython/vision-attention-ml/releases/download/v1.0.0/roi224-v1.0.0.zip"
ROI_HASH = "4e60994c52ab705aeecef66f155fba59148763d741621f993f6ff45a3f47237d"
HASHES = {
    "src/models/mobilevit_s.py":"b995470f4a4123a497a7fb350e7bd0b23fea96c9392da0e7fd35ceaa70a1f94d",
    "src/models/mobilevit_s_variants.py":"90161750c22ab0bcc7b942b4df132fd8dfa6747ca20e6749d8abdb21f564c852",
    "src/datasets/transforms.py":"800cc53ce273a55df553560f2b7acef5663e3b218f3ce057bfbba2010f599535",
    "checkpoints/mobilevit_s_ms_se_seed42.pth":"07a696806e5051c5678a52ba6284c3bdb040cfe70a19cfca4afea8706f58aa7f",
    "checkpoints/mobilevit_s_ms_se_seed123.pth":"9bf721478c7c03bb89a193c379685f2f44da1f08dddcbce888f3b854fe29611f",
    "checkpoints/mobilevit_s_ms_se_seed2026.pth":"091b9df03fe7a94d3b23272a0f9f64117744cd7efd01e698196397a1be7f1181",
}
SIZES = {"train_raw":1938, "val":342, "test_enriched":210}
METHODS = ("single", "d4_logits", "d4_probs", "d4_texture", "d4_blend")
TMP = Path(tempfile.mkdtemp(prefix="mvit_eval_"))
OUT = Path("v4_enriched_eval")
OUT.mkdir(exist_ok=True)


def download(url, path, digest):
    for n in range(3):
        try:
            with urllib.request.urlopen(url, timeout=100) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(path.name + " SHA-256 mismatch")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
            return
        except OSError:
            if n==2:
                raise
            time.sleep(3)


def save(name, data):
    tmp = OUT/(name+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(OUT/name)


def prepare():
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name()
    assert timm.__version__=="1.0.32"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    print("Device",torch.cuda.get_device_name(),torch.__version__,cv2.__version__,flush=True)
    for name, digest in HASHES.items():
        download(BASE+name,TMP/name,digest)
    for directory in ("src","src/models","src/datasets"):
        (TMP/directory/"__init__.py").touch()
    sys.path.insert(0,str(TMP))
    download(ROI,TMP/"roi.zip",ROI_HASH)
    print("Verified checkpoint, model code and ROI digests",flush=True)


def data(split):
    from src.datasets.transforms import apply_input_mode, CLASS_NAMES
    with zipfile.ZipFile(TMP/"roi.zip") as z:
        key = "data/processed/manifests/"+split+".csv"
        raw = z.read(key)
        lock = json.loads(z.read("data/processed/manifests/MANIFEST_LOCK.json"))
        assert hashlib.sha256(raw).hexdigest()==lock["files"][key]["sha256"]
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        assert len(rows)==SIZES[split]
        images = np.empty((len(rows),224,224,3),np.uint8)
        for i,r in enumerate(rows):
            assert CLASS_NAMES[int(r["label"])]==r["class_name"]
            gray=cv2.imdecode(np.frombuffer(z.read(r["filepath"]),np.uint8),cv2.IMREAD_GRAYSCALE)
            images[i]=apply_input_mode(gray,"fusion_3ch")
    return rows, torch.from_numpy(images).permute(0,3,1,2).contiguous()


def labels(rows):
    return np.array([int(row["label"]) for row in rows])


def model_for(seed):
    from src.models.mobilevit_s_variants import MobileViTSVariant
    p = TMP/f"checkpoints/mobilevit_s_ms_se_seed{seed}.pth"
    ck = torch.load(p,weights_only=True,map_location="cpu")
    assert ck["seed"]==seed and ck["model_name"]=="mobilevit_s_ms_se" and ck["input_mode"]=="fusion_3ch"
    model = MobileViTSVariant(ck["model_name"],**ck["model_kwargs"])
    model.load_state_dict(ck["model_state_dict"],strict=True)
    return model.eval().cuda(),[torch.tensor(ck[k],device="cuda").view(1,3,1,1) for k in ("norm_mean","norm_std")]


@torch.inference_mode()
def infer(model,stats,images,texture=True):
    # D4 operates on the three input channels jointly without cropping or resampling.
    blocks, desc = [], []
    mean, std = stats
    for batch in images.split(8):
        x=(batch.cuda().float()/255-mean)/std
        views=torch.cat([torch.rot90(t,k,(2,3)) for t in (x,x.flip(3)) for k in range(4)])
        net=model.backbone
        z=net.stem(views)
        pooled=[]
        for stage in net.stages:
            z=stage(z)
            if texture:
                pooled.extend((z.mean((2,3)), z.std((2,3),unbiased=False)))
        z=net.final_conv(z)
        logits=net.forward_head(z).view(8,len(x),6)
        blocks.append(logits.cpu())
        if texture:
            pooled.append(z.mean((2,3)))
            desc.append(torch.cat(pooled,dim=1).view(8,len(x),-1).mean(0).cpu())
    y=torch.cat(blocks,dim=1)
    assert torch.isfinite(y).all()
    return {"single":y[0].softmax(1).numpy(),
            "d4_logits":y.mean(0).softmax(1).numpy(),
            "d4_probs":y.softmax(2).mean(0).numpy()}, (torch.cat(desc).numpy() if texture else None)


def design(x,mean,sd):
    x=(x-mean)/sd
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)


def fit_head(features,y):
    # A fixed kernel ridge readout. Fit all statistics and coefficients on train_raw only.
    mean,sd=features.mean(0),np.maximum(features.std(0),1e-5)
    train=design(features,mean,sd)
    kernel=np.exp(2*(train@train.T-1))
    weights=np.linalg.solve(kernel+0.1*np.eye(len(y)),np.eye(6)[y])
    return dict(mean=mean,sd=sd,train=train,weights=weights)


def predict(scores,features,head):
    if head is not None:
        x=design(features,head["mean"],head["sd"])
        v=np.exp(2*(x@head["train"].T-1))@head["weights"]
        p=np.exp(10*(v-v.max(1,keepdims=True)))
        scores["d4_texture"]=p/p.sum(1,keepdims=True)
        scores["d4_blend"]=(scores["d4_texture"]+scores["d4_logits"])/2
    return scores


def choose(candidates,rows):
    y=labels(rows)
    external=np.array([r["source"] in ("severstal","xsdd") for r in rows])
    assert external.sum()==126
    stats={}
    for method in METHODS:
        correct=np.array([c[method].argmax(1)==y for c in candidates])
        stats[method]={"non_neu_val_correct":int(correct[:,external].sum()),
                       "full_val_correct":int(correct.sum())}
    # Tie breaker: full validation, then earlier (simpler) method. Same method across seeds.
    best=max(METHODS,key=lambda m:(stats[m]["non_neu_val_correct"],stats[m]["full_val_correct"]))
    return best,stats


def evaluate(y,p):
    pred=p.argmax(1)
    return dict(correct=int((pred==y).sum()),n=len(y),accuracy_pct=float((pred==y).mean()*100),
                macro_f1_pct=float(100*f1_score(y,pred,average="macro")),
                confusion_matrix=confusion_matrix(y,pred,labels=range(6)).tolist())


def run():
    prepare()
    trainrows,train=data("train_raw")
    valrows,val=data("val")
    trainids={r["origin_id"] for r in trainrows}
    valid={r["origin_id"] for r in valrows}
    assert not (trainids & valid)
    preds=[]
    for seed in SEEDS:
        model,stats=model_for(seed)
        print("Validation started",seed,flush=True)
        _,feats=infer(model,stats,train)
        head=fit_head(feats,labels(trainrows))
        np.savez(TMP/f"head{seed}.npz",**head)
        scores,feats=infer(model,stats,val)
        preds.append(predict(scores,feats,head))
        print("Validation finished",seed,flush=True)
        del model,head
    best,validation=choose(preds,valrows)
    decision=dict(validation=validation,selected=best,seed_order=SEEDS,source_commit=REV,
                  torch=str(torch.__version__),timm=timm.__version__,opencv=cv2.__version__,
                  device=torch.cuda.get_device_name(),roi_sha256=ROI_HASH,
                  selection="Max correct on non-NEU validation (378 trials), then full validation (1026), then method order.")
    save("decision.json",decision)
    print("LOCKED",json.dumps(decision),flush=True)
    del train,val
    testrows,test=data("test_enriched")
    assert not ((trainids|valid) & {r["origin_id"] for r in testrows})
    y=labels(testrows)
    assert np.bincount(y).tolist()==[35]*6
    test_preds=[]
    single=[]
    for seed in SEEDS:
        model,stats=model_for(seed)
        head=dict(np.load(TMP/f"head{seed}.npz")) if best in ("d4_texture","d4_blend") else None
        scores,features=infer(model,stats,test,texture=head is not None)
        single.append(scores["single"])
        test_preds.append(predict(scores,features,head)[best])
        del model
    results={}
    for method,ps in [("baseline",single),("selected",test_preds)]:
        each={str(s):evaluate(y,p) for s,p in zip(SEEDS,ps)}
        total=sum(z["correct"] for z in each.values())
        results[method]=dict(seeds=each,total=total,accuracy_mean_pct=100*total/630,
                             accuracy_sd_pct=float(np.std([z["accuracy_pct"] for z in each.values()],ddof=1)),
                             macro_f1_mean_pct=float(np.mean([z["macro_f1_pct"] for z in each.values()])))
    results["ensemble_separate"]=evaluate(y,np.mean(test_preds,axis=0))
    results["passed"]=results["selected"]["total"]>=568
    save("results.json",results)
    with (OUT/"predictions.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["row","seed","truth","single","selected",*[f"p_{k}" for k in range(6)]])
        for s,p,q in zip(SEEDS,single,test_preds):
            for i in range(len(y)):
                w.writerow([i,s,y[i],p[i].argmax(),q[i].argmax(),*q[i]])
    with zipfile.ZipFile("v4_enriched_eval.zip","w",zipfile.ZIP_DEFLATED) as z:
        for item in OUT.iterdir():
            if item.name in ("decision.json","results.json","predictions.csv"):
                z.write(item,item.name)
    print("RESULT",best,results["baseline"]["total"],results["selected"]["total"],
          results["selected"]["accuracy_mean_pct"],results["ensemble_separate"]["accuracy_pct"],flush=True)


if __name__=="__main__":
    run()
