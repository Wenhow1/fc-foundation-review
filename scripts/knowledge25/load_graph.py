"""Load the task-25 TSV release as a weighted CPU PyG Data object."""

from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data


def load_graph(root=Path("reports/knowledge_w_v0"), bidirectional=False):
    root = Path(root)
    nodes = pd.read_csv(root / "nodes.tsv", sep="\t")
    edges = pd.read_csv(root / "edges.tsv.gz", sep="\t")
    ids = torch.as_tensor(nodes.node_id.to_numpy(), dtype=torch.long)
    if not torch.equal(ids, torch.arange(len(nodes))):
        raise ValueError("Non-contiguous node IDs")
    index = torch.as_tensor(edges[["src", "dst"]].to_numpy().T.copy(), dtype=torch.long)
    rel = torch.as_tensor(edges.relation_id.to_numpy(), dtype=torch.long)
    w = torch.as_tensor(edges.weight.to_numpy(), dtype=torch.float)
    if bidirectional:
        index = torch.cat([index, index.flip(0)], dim=1)
        rel = rel.repeat(2)
        w = w.repeat(2)
    kind = nodes.node_type.map({"concept": 0, "disease": 1, "network": 2})
    data = Data(
        num_nodes=len(nodes),
        edge_index=index,
        edge_weight=w,
        edge_type=rel,
        node_type=torch.tensor(kind.tolist(), dtype=torch.long),
        node_id=ids,
    )
    data.validate(raise_on_error=True)
    return data
