"""Assemble the registered eight concept columns and compute spatial Pearson r and entropy rank."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1] / 'reports'
BASE = ROOT / 'sleuth_v0'
CONCEPTS = ['working_memory', 'attention', 'language', 'vision', 'inhibition',
            'valence', 'social_cognition', 'motor_execution']


def write_table(path, header, rows):
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def summarize(atlas, filename, id_fields, n, output):
    columns = []
    for concept in CONCEPTS:
        folder = ROOT/'working_memory/v328' if concept == 'working_memory' else BASE/concept
        with (folder/filename).open() as handle:
            rows = list(csv.DictReader(handle, delimiter='\t'))
        ids = [tuple(row[field] for field in id_fields) for row in rows]
        assert [int(row[0]) for row in ids] == list(range(1, n+1))
        if columns:
            assert ids == reference
        else:
            reference = ids
        columns.append([float(row['W']) for row in rows])
    w = np.column_stack(columns)
    assert w.shape == (n,8) and np.isfinite(w).all() and np.all(w >= 0)
    np.testing.assert_allclose(w.sum(axis=0), 1, atol=1e-12, rtol=0)
    corr = np.corrcoef(w, rowvar=False)
    for i in range(8):
        for j in range(i):
            np.testing.assert_allclose(corr[i,j], pearsonr(w[:,i],w[:,j]).statistic, atol=1e-12, rtol=0)
    s = np.linalg.svd(w, compute_uv=False)
    np.testing.assert_allclose(s*s, np.linalg.eigvalsh(w.T@w)[::-1], atol=1e-12)
    p = s[s>0]/s.sum()
    erank = np.exp(-p@np.log(p))
    write_table(output/f'{atlas}_W.tsv', [*id_fields,*CONCEPTS],
                [(*key,*values) for key,values in zip(reference,w,strict=True)])
    write_table(output/f'{atlas}_pearson.tsv', ['concept',*CONCEPTS],
                [(label,*r) for label,r in zip(CONCEPTS,corr,strict=True)])
    return dict(effective_rank=erank, singular_values=s.tolist(), algebraic_rank=int(np.linalg.matrix_rank(w)))


if __name__ == '__main__':
    out = BASE/'eight_concepts'
    out.mkdir(exist_ok=True)
    result = {}
    for atlas, file, fields, count in [
        ('Glasser360','sleuth_W.tsv',['ABIDE_row','ROI','volume_key'],360),
        ('Power264','power264_sleuth_W.tsv',['Power_row','x','y','z'],264)
    ]:
        result[atlas] = summarize(atlas,file,fields,count,out)
    (out/'effective_rank.json').write_text(json.dumps(result,indent=2)+'\n')
