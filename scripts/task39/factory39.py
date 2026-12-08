"""Task 37/38 adapter. Export post-attention node states for the frozen probes."""
import os
from pathlib import Path
import torch
from torch import nn
from factory38 import Frozen
from multiview23.model23 import prepare
from knowledge import Bank, Knowledge, sha


class Frozen39(nn.Module):
    matrices = Frozen.matrices
    node_matrix = Frozen.node_matrix

    def __init__(self, checkpoint, bank):
        super().__init__()
        from multiview23.model23 import Model
        config = checkpoint["config"]
        self.model = Model(config,"M5")
        state = checkpoint["model"]
        self.model.load_state_dict({k.removeprefix("base.model."):v for k,v in state.items() if k.startswith("base.model.")})
        self.knowledge = Knowledge(config["width"],Bank(bank,config["knowledge_arm"]),config["knowledge_arm"])
        self.knowledge.load_state_dict({k.removeprefix("module."):v for k,v in state.items() if k.startswith("module.")})
        self.width = config["width"]

    def forward(self,item):
        fc,xyz,cell = item
        g = prepare(fc,torch.zeros_like(fc,dtype=torch.bool),xyz,self.matrices(cell),"M5")
        b = self.model.encoder.input
        h = torch.cat((b.statistics(g.fine.x[:,:-3]),b.position(g.fine.x[:,-3:])),1)
        batch = g.fine.edge_index.new_zeros(len(h))
        for layer,norm in zip(self.model.encoder.layers,self.model.encoder.norms):
            h = norm(layer(h,g.fine.edge_index,batch,edge_attr=g.fine.edge_attr))
        return self.node_matrix(self.knowledge.nodes(h,cell),len(fc))


def load(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=False)
    assert len(checkpoint["history"]) == 10
    bank = Path(os.environ["TASK39_ROOT"])/"bank"
    from materials import verify_bank
    verify_bank(bank)
    for name in ("index.json","domains.tsv","text.npz"):
        assert sha(bank/name)==checkpoint["binding"]["files"][name]
    return Frozen39(checkpoint,bank).requires_grad_(False).eval()
