"""Team benchmark: six-class Macro-F1 (%) per seed, then mean and sample SD."""
import csv
import io
import math
import statistics

SPLITS = {
    "Clean": ("test_neu_clean", 360),
    "Glare": ("test_glare", 360),
    "Enriched": ("test_enriched", 210),
    "Blur": ("test_blur", 720),
}
SEEDS = (42, 123, 2026)


def team_scores(reports):
    if [r["seed"] for r in reports] != list(SEEDS):
        raise ValueError("Expected one report per seed in order 42, 123, 2026")
    rows = {}
    for report in reports:
        splits = report["splits"]
        row = {}
        for label, (key, n) in SPLITS.items():
            item = splits[key]
            cm = item["confusion_matrix"]
            if len(cm) != 6 or any(len(r) != 6 or sum(r) != n // 6 for r in cm):
                raise ValueError(f"Unexpected confusion matrix for {label}")
            if label == "Blur":
                a, b = (splits[f"test_blur_{px}px"]["confusion_matrix"] for px in (7, 11))
                if any(cm[i][j] != a[i][j] + b[i][j] for i in range(6) for j in range(6)):
                    raise ValueError("Blur must pool 7 px and 11 px predictions before F1")
            # Row total = TP + FN. Column total = TP + FP.
            score = 100 * statistics.mean(
                2 * cm[i][i] / (sum(cm[i]) + sum(r[i] for r in cm)) for i in range(6)
            )
            if not math.isclose(score, item["macro_f1"], abs_tol=1e-6):
                raise ValueError(f"Macro-F1 mismatch for {label}, seed {report['seed']}")
            row[label] = score
        rows[str(report["seed"])] = row
    for name, fn in [("mean", statistics.mean), ("std", statistics.stdev)]:
        rows[name] = {k: fn(rows[str(s)][k] for s in SEEDS) for k in SPLITS}
    return rows


def team_csv(rows):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["seed", *SPLITS])
    for name, row in rows.items():
        writer.writerow([name, *(f"{row[k]:.2f}" for k in SPLITS)])
    return output.getvalue()
