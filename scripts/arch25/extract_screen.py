import sys
from unittest.mock import patch
import torch
import grid_extract as ex
import screen as s
arm,t=sys.argv[1:];path=s.BASE/arm/'train/epoch_020.pt'
ck=torch.load(path,map_location='cpu',weights_only=False)
factory, make_config, make_graph = s.ScreenModel, s.config, s.graph
if 'design_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'d1127'))
    import design
    factory, make_config, make_graph = design.Design, design.config, design.graph
if 'wide_sha' in ck['config']:
    sys.path[:0]=[str(s.BASE/'wide30'),str(s.BASE/'seeds29'),str(s.BASE/'d1127')]
    import wide
    make_config, make_graph, factory = wide.config, wide.rep.graph, wide.rep.factory
if 'm3_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'follow30'))
    import m3
    make_config = m3.config
if 'replicate_sha' in ck['config']:
    sys.path[:0]=[str(s.BASE/'seeds29'),str(s.BASE/'d1127')]
    import replicate
    make_config, make_graph = replicate.config, replicate.graph
    factory = replicate.factory
if 'masking_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'stress29'))
    import m1
    make_config = m1.config
if 'raw_sha' in ck['config']:
    import raw
    factory, make_config = raw.Model, raw.config
if 'connection_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/('full28' if arm == 'C28-full' else 'connection28')))
    import control
    factory, make_config, make_graph = control.Model, control.config, control.graph
if arm == 'E22':
    sys.path.insert(0,str(s.BASE/'width22'))
    from width import config as make_config
if arm in ('E10','E10b','E11','E12') and 'extension_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'ext'))
    import extension
    factory, make_config, make_graph = extension.model, extension.config, extension.graph
if 'input_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'input26'))
    import ablation
    factory, make_config, make_graph = ablation.model, ablation.config, ablation.graph
if 'edge_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'edge26'))
    import edges
    factory, make_config, make_graph = edges.model, edges.config, edges.graph
    ex.configure_encoder = edges.configure
if 'sparse_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'edge26'))
    import sparse21
    make_config, make_graph = sparse21.config, sparse21.graph
if 'knowledge512_sha' in ck['config']:
    sys.path.insert(0,str(s.BASE/'know512'))
    import pilot
    factory, make_config, make_graph = pilot.Model, pilot.config, pilot.graph
assert ck['config']==make_config(arm) and ck['step']==82260
# For E7 the graph wrapper carries the visible input profile, including in frozen inference.
cfg=ck['config'].copy()
if arm=='E7':cfg['scales']=['wrapper']
with patch.object(ex.engine,'build_model',lambda _:factory(ck['config'])),patch.object(ex.engine,'graph',lambda _,*args:make_graph(ck['config'],*args)):
    ex.extract_checked(arm,t,False,path,cfg,ck,s.BASE)
