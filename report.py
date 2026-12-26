"""Recompute detection metrics from the held-out aggregate counts."""
import csv
from pathlib import Path
with Path(__file__).with_name('metrics.csv').open() as f:
    rows = list(csv.DictReader(f))
for row in rows:
    tp, fp, fn = (int(row[k]) for k in ('TP', 'FP', 'FN'))
    precision, recall = tp/(tp+fp), tp/(tp+fn)
    for key, value in [('Precision', precision), ('Recall', recall)]:
        assert abs(float(row[key])-value) < 1e-6
    print(row['Model'], f'precision {precision:.2%}, recall {recall:.2%}, F1 {2*tp/(2*tp+fp+fn):.4f}')
print('Relative reduction in false positives: {:.1%}'.format(1-int(rows[1]['FP'])/int(rows[0]['FP'])))
