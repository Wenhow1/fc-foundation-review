"""Pin the pre-scoring geometry and its checks for every formal task-23 invocation."""
import hashlib
import json
import os
from pathlib import Path

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verified_release():
    checks=Path(os.environ['FC_MV_CHECK'])
    gate=json.loads((checks/'release.json').read_text())
    assert gate['protocol_commit']=='b98c841' and gate['radius_mm']==10
    assert gate['passed_cells']==26 and gate['parity_steps']==50
    assert gate['base_index_sha256']==digest(Path(os.environ['FC_MV_MATRICES'])/'index.json')
    assert gate['fine_index_sha256']==digest(Path(os.environ['FC_FINE_MATRICES'])/'index.json')
    for name,expected in gate['checks'].items():assert digest(checks/name)==expected
    return gate
