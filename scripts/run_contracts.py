import datetime,hashlib,json,platform,unittest,sys
from pathlib import Path
import torch,torch_geometric
root=Path(__file__).resolve().parents[1]
suite=unittest.defaultTestLoader.discover(str(root/'tests'))
result=unittest.TextTestRunner(verbosity=2).run(suite)
report={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'passed':result.wasSuccessful(),'device':'cpu','python':platform.python_version(),'torch':torch.__version__,'torch_geometric':torch_geometric.__version__,'source_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['src','tests','scripts'] for p in (root/folder).rglob('*.py')},'scope':'synthetic correctness and bounded fitting; no scientific performance claim'}
report['synthetic_fit'] = getattr(sys.modules.get('test_contracts'), 'FIT_METRICS', {})
(root/'reports').mkdir(exist_ok=True)
(root/'reports/contracts.json').write_text(json.dumps(report,indent=2))
sys.exit(0 if result.wasSuccessful() else 1)
