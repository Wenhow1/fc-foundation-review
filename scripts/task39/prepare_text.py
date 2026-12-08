"""Use task 36's verified tokenizer, weights, pooling and exact 59 gallery texts."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

out = Path(sys.argv[1]).resolve()
registry = pd.read_csv(sys.argv[2], sep="\t").sort_values("domain")
from alignment import Frozen, PR, vocab
torch.set_num_threads(1)
t = vocab()
cache = np.load(PR / "described.npy")
folds = pd.read_csv("aggregate/concept_folds.tsv",sep="\t")
np.testing.assert_array_equal(t.term_id,folds.term_id)
encoder = Frozen()
text, groups = [], []
for i, row in enumerate(registry.itertuples()):
    match = np.flatnonzero((t["query"] == row.target) & (t.node_type == "concept"))
    if len(match):
        j, = match
        text.append(cache[j])
        groups.append(int(folds.group_id.iloc[j]))
    else:
        assert row.provenance in ("extended_CA","domain_description")
        text.append(encoder.encode([row.target + ". " + row.text])[0])
        groups.append(-1-i)
C = np.stack(text)
assert C.shape == (59,768)
np.testing.assert_allclose(np.linalg.norm(C,axis=1),1,atol=1e-5)
np.savez_compressed(out, C=C, groups=groups, domains=registry.domain.to_numpy(dtype=str))
