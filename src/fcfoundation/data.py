"""Audited FC views; preserve atlas identity and variable node counts.
No coordinate inference, adjacency thresholding, normalization or split assignment.
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class FCSubjectDataset(Dataset):
    def __init__(self, manifest, audit_records, atlas_metadata, subject_keys=None):
        with open(manifest) as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        self.rows = [r for r in rows if subject_keys is None or (r['dataset_id'], r['subject_id']) in subject_keys]
        keys = [(r['dataset_id'], r['subject_id']) for r in self.rows]
        if len(set(keys)) != len(keys):
            raise ValueError('Repeated participant key in manifest')
        if subject_keys is not None and set(keys) != set(subject_keys):
            raise ValueError('Requested participant missing from manifest')
        self.audit = {}
        with open(audit_records) as f:
            for line in f:
                r = json.loads(line)
                self.audit[r['path']] = r
        self.metadata = {}
        for p in Path(atlas_metadata).rglob('*.json'):
            r = json.loads(p.read_text())
            self.metadata[(r['dataset_id'], r['atlas'])] = r

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        paths = list(json.loads(r['core_fc_paths']).values()) + list(json.loads(r['additional_numeric_pass_paths']).values())
        views = []
        for path in paths:
            a = self.audit[path]
            if not a['numeric_candidate']:
                raise ValueError('View failed source audit')
            if (a['dataset_id'], a['subject_id'], a['scan_directory']) != (r['dataset_id'], r['subject_id'], r['scan_directory']):
                raise ValueError('Participant or scan mismatch')
            meta = self.metadata[(r['dataset_id'], a['atlas'])]
            fc = np.loadtxt(a['txt_path'], dtype=np.float32)
            validate_fc(fc, len(meta['labels']))
            views.append({'atlas_id': a['atlas'], 'fc': torch.from_numpy(fc),
                          'roi_labels': tuple(meta['labels']), 'source_path': a['txt_path'],
                          'coordinates': None, 'coordinate_status': 'pending_semantic_audit'})
        if not views or len({v['atlas_id'] for v in views}) != len(views):
            raise ValueError('Empty or repeated atlas views')
        return {'subject_key': (r['dataset_id'], r['subject_id']),
                'scan_directory': r['scan_directory'], 'split': r['split'], 'views': views}

def validate_fc(fc, n):
    if fc.shape != (n, n):
        raise ValueError('FC shape differs from atlas labels')
    if not np.isfinite(fc).all():
        raise ValueError('Nonfinite FC requires explicit missing-region policy')
    if not np.allclose(fc, fc.T, rtol=0, atol=1e-6):
        raise ValueError('Asymmetric FC')
    if np.max(np.abs(fc)) > 1.000001:
        raise ValueError('Expected Pearson FC range')

def collate_subjects(samples):
    """Ragged views: never pad or resize FC to a common atlas dimension.
    owner maps each view to its participant within this batch. Missing views
    are represented by absence, never by a zero matrix. Subjects must be unique.
    """
    keys = [s['subject_key'] for s in samples]
    if len(set(keys)) != len(keys):
        raise ValueError('Repeated participant within batch')
    views, owners = [], []
    for i, s in enumerate(samples):
        if not s['views']:
            raise ValueError('Each participant needs at least one view')
        for v in s['views']:
            views.append(v)
            owners.append(i)
    return {'subject_keys': keys, 'views': views,
            'view_owner': torch.tensor(owners, dtype=torch.long),
            'node_counts': torch.tensor([v['fc'].shape[0] for v in views]),
            'splits': [s['split'] for s in samples]}
