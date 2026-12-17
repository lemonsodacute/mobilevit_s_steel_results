"""Regenerate the report tables using the archived Kaggle exports, without training."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "V6 Clean": "v6/clean",
    "V6 BlurPool": "v6_blurpool/results",
    "V7 Clean": "v7/clean",
    "V7 Lite": "v7_lite/results",
    "V8 Clean": "v8_clean/results",
    "V9 Clean": "v9_clean/results",
}
FOLDER = ROOT / "reports/tables"
UNIFIED = ROOT / "reports/unified_4models"
SEEDS = [42, 123, 2026]
SPLITS = dict(val="val", neu_clean="test_neu_clean", enriched="test_enriched",
              blur_7px="test_blur_7px", blur_11px="test_blur_11px",
              blur="test_blur", glare="test_glare")


def read(path):
    return json.loads(path.read_bytes())


def export(name, rows, title, folder=FOLDER):
    columns = list(rows[0])
    assert all(list(row) == columns for row in rows)
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (folder / (name + ".json")).write_bytes((json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode())
    def line(values):
        return "| " + " | ".join(str(x) for x in values) + " |"
    md = ["# " + title, "", line(columns), line(["---" if isinstance(rows[0][key], str)
                                                   else "---:" for key in columns])]
    md += [line(row.values()) for row in rows]
    (folder / (name + ".md")).write_bytes(("\n".join(md) + "\n").encode())


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    UNIFIED.mkdir(parents=True, exist_ok=True)
    comparison, reports, stress, paired = [], {}, [], []
    for label, path in RUNS.items():
        root = ROOT / "experiments" / path
        runs = [read(next((root / "evaluation").glob(f"*seed{s}_evaluation.json"))) for s in SEEDS]
        assert [r["seed"] for r in runs] == SEEDS
        reports[label] = runs
        row = {"Phiên bản": label, "Params (M)": round(runs[0]["params_m"], 4),
               "MACs (G)": round(runs[0]["macs_g"], 4)}
        def summary(values):
            return f"{mean(values):.2f} ± {stdev(values):.2f}"
        row["T4 (ms)"] = summary([r["gpu_latency_ms"] for r in runs])
        for key, header in [("val","Val"), ("neu_clean","Clean"), ("glare","Glare"),
                            ("enriched","Enriched"), ("blur","Blur")]:
            row[header] = summary([r["splits"][SPLITS[key]]["macro_f1"] for r in runs])
        comparison.append(row)
    runs = reports["V9 Clean"]
    audit = read(FOLDER / "v9_data_audit.json")
    split_rows = [dict(split=k, **v) for k, v in audit["partitions"].items()]
    export("table1_data_splits", split_rows, "Các phân vùng gốc và số ảnh huấn luyện ngoại tuyến")
    export("table2_main_comparison", comparison,
           "MobileViT-S theo giao thức Clean, Macro-F1 (%) và độ lệch chuẩn mẫu")
    base = reports["V8 Clean"]
    for old, new in zip(base, runs):
        def f(r, k):
            return r["splits"][k]["macro_f1"]
        paired.append(dict(seed=new["seed"], best_epoch_v8=old["best_epoch"], best_epoch_v9=new["best_epoch"],
                           blur_v8=round(f(old,"test_blur"), 2),
                           blur_v9=round(f(new,"test_blur"), 2),
                           **{k+"_delta_pp": round(f(new, k)-f(old, k), 4) for k in SPLITS.values()}))
    export("table3_arch_ablation", paired, "V9 trừ V8 theo từng seed, đơn vị điểm phần trăm")
    v9 = dict(model_key="mobilevit_s_v9", model="MobileViT-S V9 Clean", seeds=len(runs),
              params_m=round(runs[0]["params_m"], 4), macs_g=round(runs[0]["macs_g"], 4),
              file_mb=round(mean(r["file_size_mb"] for r in runs), 2),
              gpu_ms_mean=round(mean(r["gpu_latency_ms"] for r in runs), 3),
              cpu_ms_mean=round(mean(r["cpu_latency_ms"] for r in runs), 3))
    classes, compact = [], []
    for key, split in SPLITS.items():
        points = [r["splits"][split] for r in runs]
        scores = [i["macro_f1"] for i in points]
        v9[key+"_f1_mean"] = round(mean(scores), 2)
        if key not in ("blur_7px", "blur_11px"):
            v9[key+"_f1_std"] = round(stdev(scores), 2)
        stress.append(dict(split=split, n=points[0]["num_samples"],
                           **{f"seed{s}": round(v, 2) for s, v in zip(SEEDS, scores)},
                           macro_f1_mean=round(mean(scores), 2), macro_f1_std=round(stdev(scores), 2)))
        for label in runs[0]["class_names"]:
            row = dict(split=split, class_name=label)
            for metric in ("f1","precision","recall"):
                values = [i["per_class_"+metric][label] for i in points]
                row[metric+"_mean"] = round(mean(values), 2)
                row[metric+"_std"] = round(stdev(values), 2)
            classes.append(row)
            compact.append(dict(model_key=v9["model_key"], model=v9["model"],
                                **{k: row[k] for k in ("split","class_name","f1_mean","f1_std")}))
    export("table4_stress_test", stress, "Bảy tập đánh giá V9, Macro-F1 (%)")
    export("table5_per_class_metrics", classes, "V9 theo từng lớp, trung bình và độ lệch chuẩn mẫu (%)")
    (FOLDER / "all_checkpoints_eval.json").write_bytes((json.dumps(runs, indent=2)+"\n").encode())
    export("unified_main_comparison", [v9], "Hàng V9 từ Kaggle T4 riêng, chưa đo chung bốn mô hình", UNIFIED)
    export("unified_per_class_metrics", compact, "F1 theo lớp của riêng V9 (%)", UNIFIED)
    key=v9["model_key"]
    env=read(ROOT/"environment.json")
    def write(name,obj):
        (UNIFIED/name).write_bytes((json.dumps(obj, ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    write("environment.json", dict(python=env["runs"][0]["python"], platform="Kaggle",
          torch=env["torch"],device="cuda",gpu_name=env["runs"][0]["gpu"]))
    write("checkpoints_config.json",{key:[
        dict(seed=r["seed"],path=r["checkpoint_path"],
             model_kwargs={"num_classes":env["num_classes"],"dropout":env["dropout"]})
        for r in runs]})
    (UNIFIED/"histories").mkdir(exist_ok=True)
    records=[]
    for r in runs:
        seed=r["seed"]
        hist=ROOT/"histories"/f"{key}_seed{seed}_history.json"
        (UNIFIED/"histories"/f"{key}_seed{seed}.json").write_bytes(hist.read_bytes())
        item=dict(model_key=key)
        for k in ("seed","checkpoint_path","params_m","macs_g","file_size_mb",
                  "gpu_latency_ms","gpu_fps","cpu_latency_ms","cpu_fps"):
            item[k]=r[k]
        dep=read(ROOT/"deploy"/f"{key}_seed{seed}_deploy.json")
        item.update(deploy_max_abs_diff=dep["deploy_max_abs_diff"],splits={})
        for name,scores in r["splits"].items():
            measures=("accuracy","macro_f1","macro_precision","macro_recall","per_class_f1")
            item["splits"][name]={k:scores[k] for k in measures}
            item["splits"][name].update(roc_auc=None,pr_ap=None,silhouette=None,dbi=None)
        item["progressive_blur"]={px:r["splits"][name]["macro_f1"] for px,name in
                                  [("0px","test_neu_clean"),("7px","test_blur_7px"),
                                   ("11px","test_blur_11px")]}
        item["progressive_glare"]={}
        records.append(item)
    write("unified_all_runs.json",{key:records})
    hardware = read(ROOT / "deploy/v8_hardware.json")
    assert len(hardware) == 6 and all("T4" in r["gpu"] for r in hardware)
    timings = []
    for version, deployed, records in [
        ("V8", False, [r for r in hardware if not r["deploy"]]),
        ("V8", True, [r for r in hardware if r["deploy"]]),
        ("V9", False, runs),
        ("V9", True, [read(ROOT/"deploy"/f"{key}_seed{s}_deploy.json") for s in SEEDS]),
    ]:
        assert [r["seed"] for r in records] == SEEDS
        values=[r["gpu_latency_ms"] for r in records]
        timings.append(dict(model=version, deploy=deployed, params_m=records[0]["params_m"],
                            macs_g=records[0]["macs_g"], **{f"seed{s}_ms":round(x,4) for s,x in zip(SEEDS,values)},
                            mean_ms=round(mean(values),4),std_ms=round(stdev(values),4)))
    export("deployment",timings,"Đo lại V8 và V9 trong cùng phiên T4, batch 1, 100 lượt làm nóng và 300 lượt đo")
    print("5 tables, 3 seeds, 7 splits and 42 class metrics")


if __name__ == "__main__":
    main()
