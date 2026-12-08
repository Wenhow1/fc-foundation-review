"""Keep CPU masks and data ordering, run the trainable graph network on its assigned device."""
from torch_geometric.data import Batch
from .model import SharedGPS


class DeviceGPS(SharedGPS):
    def encode(self, batch):
        device = self.input.weight.device
        return super().encode(batch.to(device))

    def forward(self, graphs):
        if not graphs:
            raise ValueError("Empty graph batch")
        sizes = [g.num_nodes for g in graphs]
        nodes = self.encode(Batch.from_data_list(graphs))
        return [self.decode(h).cpu() for h in nodes.split(sizes)]
