"""Standard-library checks for the publication. No model download or GPU needed."""
import csv
import hashlib
import json
import re
import unittest
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "experiments/v8_clean"
SEEDS = [42,123,2026]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestV8(unittest.TestCase):
    def test_archive_parity(self):
        for base in (ROOT, ROOT / "experiments/v4", V8):
            for path, digest in read(base/"ARTIFACTS_SHA256.json").items():
                self.assertEqual(sha(base/path),digest,path)
        for part in ("src","configs","data","scripts","monitor.py","macro_f1.py",
                     "check_data.py","reference_val.json","validation_compare.py"):
            item=V8/"trial"/part
            for p in ([item] if item.is_file() else item.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    self.assertEqual(sha(p),sha(ROOT/p.relative_to(V8/"trial")),str(p))
        self.assertEqual(sha(ROOT/"configs/default.yaml"),sha(ROOT/"configs/mobilevit_s.yaml"))
        for part in ("checkpoints","histories","evaluation","environment.json","transfer.json",
                     "summary.csv","metrics.csv"):
            item=V8/"results"/part
            for p in ([item] if item.is_file() else item.rglob("*")):
                if p.is_file():
                    self.assertEqual(sha(p),sha(ROOT/p.relative_to(V8/"results")),str(p))
        for prefix,dst in (("19","01"),("20","03")):
            self.assertEqual(sha(next(V8.glob(prefix+"*.ipynb"))),
                             sha(next((ROOT/"notebooks").glob(dst+"*.ipynb"))))

    def test_protocol(self):
        e=read(ROOT/"environment.json")
        self.assertEqual(e["seeds"],SEEDS)
        self.assertEqual((e["model_name"],e["pretrained"],e["batch_size"],e["epochs"]),
                         ("mobilevit_s_v8",False,32,80))
        for k in ("blur_probability","flip_horizontal","flip_vertical","transpose",
                  "crop_probability","contrast","ema_decay"):
            self.assertEqual(e["recipe"][k],0)
        self.assertEqual(e["recipe"]["source_weights"],{"neu_det":1,"xsdd":1,"severstal":1})
        self.assertEqual(e["recipe"]["repmsdw_stages"],[2,3,4])
        self.assertEqual(len(list((ROOT/"checkpoints").glob("*.pth"))),3)
        rows=read(ROOT/"histories/all_epochs.json")
        self.assertEqual(len(rows),240)
        for s in SEEDS:
            records=[r for r in rows if r["seed"]==s]
            self.assertEqual([r["epoch"] for r in records],list(range(1,81)))
            for i,r in enumerate(records,1):
                self.assertEqual(r,read(ROOT/f"histories/seed{s}/epochs/epoch_{i:03d}.json"))

    def test_metrics(self):
        reports=[read(ROOT/f"evaluation/mobilevit_s_v8_seed{s}_evaluation.json") for s in SEEDS]
        rows=read(ROOT/"reports/tables/table4_stress_test.json")
        self.assertEqual(len(rows),7)
        for row in rows:
            scores=[]
            for s,report in zip(SEEDS,reports):
                matrix=report["splits"][row["split"]]["confusion_matrix"]
                self.assertEqual(sum(map(sum,matrix)),row["n"])
                score=mean(200*matrix[i][i]/(sum(matrix[i])+sum(col))
                           for i,col in enumerate(zip(*matrix)))
                self.assertAlmostEqual(score,report["splits"][row["split"]]["macro_f1"])
                self.assertEqual(round(score,2),row[f"seed{s}"])
                scores.append(score)
            self.assertEqual(round(mean(scores),2),row["macro_f1_mean"])
            self.assertEqual(round(stdev(scores),2),row["macro_f1_std"])
        table=read(ROOT/"reports/unified_4models/unified_main_comparison.json")
        self.assertEqual(len(table),1)
        for col,split in (("val","val"),("neu_clean","test_neu_clean"),("glare","test_glare"),
                          ("enriched","test_enriched"),("blur","test_blur"),
                          ("blur_7px","test_blur_7px"),("blur_11px","test_blur_11px")):
            row=next(r for r in rows if r["split"]==split)
            self.assertEqual(row["macro_f1_mean"],table[0][col+"_f1_mean"])
        self.assertEqual(len(read(ROOT/"reports/tables/table5_per_class_metrics.json")),42)

    def test_team_export(self):
        team=ROOT/"reports/unified_4models"
        key="mobilevit_s_v8"
        config=read(team/"checkpoints_config.json")[key]
        runs=read(team/"unified_all_runs.json")[key]
        self.assertEqual([entry["seed"] for entry in config],SEEDS)
        self.assertEqual([run["seed"] for run in runs],SEEDS)
        for entry,run in zip(config,runs):
            s=entry["seed"]
            self.assertEqual(entry["path"],run["checkpoint_path"])
            self.assertTrue((ROOT/entry["path"]).is_file())
            self.assertEqual(entry["model_kwargs"],{"num_classes":6,"dropout":0.2})
            self.assertEqual(sha(team/f"histories/{key}_seed{s}.json"),
                             sha(ROOT/f"histories/{key}_seed{s}_history.json"))
            source=read(ROOT/f"evaluation/{key}_seed{s}_evaluation.json")
            self.assertEqual(set(run["splits"]),set(source["splits"]))
            for split, row in run["splits"].items():
                self.assertEqual(row["macro_f1"],source["splits"][split]["macro_f1"])
                self.assertEqual(row["per_class_f1"],source["splits"][split]["per_class_f1"])

    def test_navigation(self):
        for doc in [ROOT/"README.md",ROOT/"DESIGN.md",ROOT/"reports/Bao_Cao_Do_An.md",
                    ROOT/"docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md",ROOT/"reports/README.md",
                    ROOT/"experiments/v4/README_V4.md",ROOT/"reports/unified_4models/README.md"]:
            for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
                if not link.startswith(("https://","http://","#")):
                    self.assertTrue((doc.parent/link.split("#")[0]).exists(),(doc,link))
        for path in (ROOT/"notebooks").glob("*.ipynb"):
            for c in read(path)["cells"]:
                if c["cell_type"]=="code":
                    compile("".join(c["source"]),str(path),"exec")
