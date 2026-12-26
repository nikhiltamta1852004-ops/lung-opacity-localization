"""Test the saved results and the original notebook scorer without private files."""
import ast
from collections import defaultdict
import contextlib
import csv
import io
from pathlib import Path
import unittest

import nbformat
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = nbformat.read(ROOT / "notebooks/rsna_yolo11n.ipynb", as_version=4)
CODE = [c for c in NOTEBOOK.cells if c.cell_type == "code"]


def rows(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


class ExperimentTests(unittest.TestCase):
    def test_source(self):
        nbformat.validate(NOTEBOOK)
        self.assertEqual(len(CODE), 22)
        for i, cell in enumerate(CODE):
            compile(cell.source, f"cell {i}", "exec")
            self.assertFalse(cell.outputs)
            self.assertIsNone(cell.execution_count)

    def test_histories(self):
        for name in ("baseline", "clahe"):
            history = rows(f"results/{name}_epochs.csv")
            self.assertEqual([int(r["epoch"]) for r in history], list(range(1, 16)))

    def test_archived_metrics(self):
        results = rows("metrics.csv")
        self.assertEqual([r["Model"] for r in results], ["Baseline", "CLAHE"])
        for row in results:
            tp, fp, fn = (int(row[k]) for k in ("TP", "FP", "FN"))
            self.assertEqual(tp + fn, 1474)
            self.assertAlmostEqual(float(row["Precision"]), tp / (tp + fp))
            self.assertAlmostEqual(float(row["Recall"]), tp / (tp + fn))
            self.assertAlmostEqual(float(row["F1"]), 2 * tp / (2 * tp + fp + fn))

    def test_heldout_scorer(self):
        # Two ground-truth boxes. One duplicate detection and one below threshold.
        box = [5, 5, 10, 10]
        coco = COCO()
        coco.dataset = {
            "info": {}, "categories": [{"id": 1, "name": "opacity"}],
            "images": [{"id": i} for i in (1, 2)],
            "annotations": [
                dict(id=i, image_id=i, category_id=1, bbox=box, area=100, iscrowd=0)
                for i in (1, 2)
            ]
        }
        env = dict(coco_gt=coco, COCOeval=COCOeval, defaultdict=defaultdict,
                   gt_by_id={1: [box], 2: [box]}, np=np,
                   id_map={"a": 1, "b": 2}, cut1=150, cut2=250)
        # Load just the two scoring functions. Training and I/O cells stay idle.
        for node in ast.parse(CODE[19].source).body:
            if isinstance(node, ast.FunctionDef) and node.name in {"iou_xywh", "calculate_metrics"}:
                exec(compile(ast.Module([node], type_ignores=[]), "scorer", "exec"), env)
        self.assertEqual(env["iou_xywh"](box, [30, 30, 5, 5]), 0)
        predictions = [dict(image_id=i, category_id=1, score=score, bbox=box)
                       for i, score in [(1, .9), (1, .25), (2, .24)]]
        with contextlib.redirect_stdout(io.StringIO()):
            coco.createIndex()
            result = env["calculate_metrics"](predictions)
        self.assertEqual([result[k] for k in ("TP", "FP", "FN")], [1, 1, 1])
        self.assertEqual(result["F1"], .5)


if __name__ == "__main__":
    unittest.main()
