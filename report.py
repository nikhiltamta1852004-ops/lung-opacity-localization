"""Recompute detection metrics from the held-out aggregate counts."""
import csv
from math import isclose
from pathlib import Path


def main():
    with Path(__file__).with_name("metrics.csv").open() as source:
        rows = {row["Model"]: row for row in csv.DictReader(source)}

    for name in ("Baseline", "CLAHE"):
        row = rows[name]
        tp, fp, fn = (int(row[key]) for key in ("TP", "FP", "FN"))
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
        for key, value in (("Precision", precision), ("Recall", recall), ("F1", f1)):
            if not isclose(float(row[key]), value, abs_tol=1e-6):
                raise ValueError(f"{name}: {key} disagrees with the recorded counts")
        print(f"{name}: precision {precision:.2%}, recall {recall:.2%}, F1 {f1:.4f}")

    reduction = 1 - int(rows["CLAHE"]["FP"]) / int(rows["Baseline"]["FP"])
    print(f"Relative reduction in false positives: {reduction:.1%}")


if __name__ == "__main__":
    main()
