"""Mean signed connectivity to independently defined cortical networks."""
import csv
import torch
from torch import nn
from .model import SharedGPS, build_graph


def membership(path, row_column, nodes):
    with path.open(newline='') as handle:
        rows=list(csv.DictReader(handle,delimiter='\t'))
    groups=torch.zeros(nodes,12)
    assert len(rows)==360 and len({row['ROI'] for row in rows})==360
    for row in rows:
        i=int(row[row_column])-1
        k=int(row['network_1based'])-1
        assert 0<=i<nodes and 0<=k<12 and not groups[i].any()
        groups[i,k]=1
    assert groups.sum()==360 and (groups.sum(0)>0).all()
    return groups


def augmented_graph(fc, mask, groups):
    graph=build_graph(fc,mask)
    features=fc.new_zeros(len(fc),12)
    if groups is not None:
        # Derive sums and counts from exactly the off-diagonal edges present in the input graph.
        visible=torch.zeros_like(fc)
        values=torch.zeros_like(fc)
        i,j=graph.edge_index
        visible[i,j]=1
        values[i,j]=graph.edge_attr[:,0]
        features=(values @ groups)/(visible @ groups).clamp_min(1)
    graph.x=torch.cat((graph.x,features),dim=1)
    return graph


class NetworkGPS(SharedGPS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        original=self.input
        expanded=nn.Linear(original.in_features+12,original.out_features)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:,:original.in_features].copy_(original.weight)
            expanded.bias.copy_(original.bias)
        self.input=expanded
