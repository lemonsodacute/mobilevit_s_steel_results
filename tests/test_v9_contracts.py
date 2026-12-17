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
V9 = ROOT / "experiments/v9_clean"
SEEDS = [42,123,2026]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestV9(unittest.TestCase):
    def test_archive_parity(self):
        for base in (ROOT, ROOT / "experiments/v4", V8, V9):
            for path, digest in read(base/"ARTIFACTS_SHA256.json").items():
                self.assertEqual(sha(base/path),digest,path)
        for part in ("src","configs","data","scripts","monitor.py","macro_f1.py",
                     "check_data.py","reference_val.json","validation_compare.py","v9_deploy.py","v8_sha.json"):
            item=V9/"trial"/part
            for p in ([item] if item.is_file() else item.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    self.assertEqual(sha(p),sha(ROOT/p.relative_to(V9/"trial")),str(p))
        self.assertEqual(sha(ROOT/"configs/default.yaml"),sha(ROOT/"configs/mobilevit_s.yaml"))
        for part in ("deploy","checkpoints","histories","evaluation","environment.json","transfer.json",
                     "summary.csv","metrics.csv"):
            item=V9/"results"/part
            for p in ([item] if item.is_file() else item.rglob("*")):
                if p.is_file():
                    self.assertEqual(sha(p),sha(ROOT/p.relative_to(V9/"results")),str(p))
        for prefix, dst in (("19",None),("20","03_Results_MobileViT_S_V8.ipynb")):
            archived = next(V8.glob(prefix+"*.ipynb"))
            if dst:
                self.assertEqual(sha(archived),sha(ROOT/"notebooks"/dst))
            else:
                self.assertTrue(archived.exists())
        for directory in ("checkpoints","evaluation","histories"):
            for path in (V8/"results"/directory).glob("mobilevit_s_v8_seed*"):
                self.assertEqual(sha(path),sha(ROOT/directory/path.name))

    def test_kaggle_code_and_results(self):
        import base64
        import nbformat as nb
        train=nb.read(ROOT/"notebooks/01_Train_Pipeline.ipynb",as_version=4)
        original=nb.read(next(V9.glob("21_*.ipynb")),as_version=4)
        self.assertEqual(len(train.cells),len(original.cells))
        for a,b in zip(train.cells,original.cells):
            if a.cell_type=="code":
                self.assertEqual(a.source,b.source.replace('MODE = "TRAIN"  #','MODE = "VIEW"  #'))
        context={}
        for cell in train.cells:
            if cell.cell_type=="code":
                exec(cell.source,context)
        self.assertEqual(context["MODE"],"VIEW")
        self.assertEqual(base64.b64decode(context["SUPPORT"]),(V9/"results/source_v9.zip").read_bytes())
        view=nb.read(ROOT/"notebooks/03_Results_MobileViT_S_V9.ipynb",as_version=4)
        state={}
        for cell in view.cells:
            if cell.cell_type=="code":
                self.assertTrue(cell.outputs)
                if not cell.source.startswith("from IPython"):
                    exec(cell.source,state)
        self.assertEqual(len(state["checks"]),21)
        for key,exp in (("8",V8),("9",V9)):
            for seed in SEEDS:
                f=exp/"results/evaluation"/f"mobilevit_s_v{key}_seed{seed}_evaluation.json"
                src=read(f)
                for split,record in src["splits"].items():
                    self.assertEqual(record["confusion_matrix"],state["runs"][key][str(seed)]["matrices"][split])
                    self.assertAlmostEqual(record["macro_f1"],state["score"](key,str(seed),split))
        for seed in SEEDS:
            self.assertEqual(state["history"][str(seed)],read(ROOT/f"histories/mobilevit_s_v9_seed{seed}_history.json"))

    def test_deploy(self):
        for seed in SEEDS:
            base=f"mobilevit_s_v9_seed{seed}"
            record=read(ROOT/f"deploy/{base}_deploy.json")
            src=read(ROOT/f"evaluation/{base}_evaluation.json")
            self.assertEqual(record["best_epoch"],src["best_epoch"])
            for k,item in record["splits"].items():
                self.assertEqual(item["changed_predictions"],0)
                self.assertEqual(item["confusion_matrix"],src["splits"][k]["confusion_matrix"])
        self.assertEqual(len(read(ROOT/"reports/tables/deployment.json")),4)

    def test_protocol(self):
        e=read(ROOT/"environment.json")
        self.assertEqual(e["seeds"],SEEDS)
        self.assertEqual((e["model_name"],e["pretrained"],e["batch_size"],e["epochs"]),
                         ("mobilevit_s_v9",False,32,80))
        for k in ("blur_probability","flip_horizontal","flip_vertical","transpose",
                  "crop_probability","contrast","ema_decay"):
            self.assertEqual(e["recipe"][k],0)
        self.assertEqual(e["recipe"]["source_weights"],{"neu_det":1,"xsdd":1,"severstal":1})
        self.assertEqual(e["recipe"]["repmsdw_stages"],[2,3,4])
        self.assertEqual(e["recipe"]["drop_path"],0.05)
        self.assertEqual(len(list((ROOT/"checkpoints").glob("mobilevit_s_v9_seed*_best.pth"))),3)
        rows=read(ROOT/"histories/all_epochs.json")
        self.assertEqual(len(rows),240)
        for s in SEEDS:
            records=[r for r in rows if r["seed"]==s]
            self.assertEqual([r["epoch"] for r in records],list(range(1,81)))
            for i,r in enumerate(records,1):
                self.assertEqual(r,read(ROOT/f"histories/seed{s}/epochs/epoch_{i:03d}.json"))

    def test_metrics(self):
        reports=[read(ROOT/f"evaluation/mobilevit_s_v9_seed{s}_evaluation.json") for s in SEEDS]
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
        key="mobilevit_s_v9"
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
                    ROOT/"experiments/v4/README_V4.md",ROOT/"reports/unified_4models/README.md",ROOT/"reports/v8/README.md",
                    ROOT/"reports/v8/unified_4models/README.md",V9/"README.md",ROOT/"checkpoints/README.md",
                    ROOT/"histories/README.md",ROOT/"reports/v8/Bao_Cao_Do_An.md"]:
            for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
                if not link.startswith(("https://","http://","#")):
                    self.assertTrue((doc.parent/link.split("#")[0]).exists(),(doc,link))
        import nbformat as nb
        for path in (ROOT/"notebooks").rglob("*.ipynb"):
            nb.validate(nb.read(path,as_version=4))
            for c in read(path)["cells"]:
                if c["cell_type"]=="code":
                    compile("".join(c["source"]),str(path),"exec")
