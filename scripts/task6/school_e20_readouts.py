"""School-only frozen H1 lanes for the two signed design-Clean encoder comparisons."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


BASE = Path('/data2/project-user/neurostorm_2d/fc_foundation')
TASK6 = BASE / 'task6'
RUNTIME = BASE / 'school_move_3132'
TRAIN = TASK6 / 'school-v2-probes'
ROOT = TASK6 / 'school-v2-readouts'
CODE = Path(__file__).resolve().parent
ARMS = ('profile-mask-30', 'pretrain-1L')
TASKS = ('ucla', 'adhd', 'asd')
MANIFEST = '39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66'
RECEIPT = '3e28d7e3ed02c2641672253599b70beb1ad4ec863faa3863b5173981f0cb4004'
TRAIN_PACKAGE = 'cf3a1ddf37c5e4ac19ce88eb488f5b6feb1dd2991bd29564c49d4aaef278f9cb'
MODULES = ('v2_train.py', 'v2_model.py', 'v2_release.py', 'formal_bn.py', 'anticollapse.py', 'school_v2_probes.py')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def location(arm, preflight):
    return TRAIN / ('smoke' if preflight else 'train') / 'design-region-v1/design-clean' / (arm + '-b16-w0.1')


def runtime():
    os.environ.pop('FC_DEV20_VARIANT', None)
    os.environ.update(CUDA_VISIBLE_DEVICES='', FC_RUNTIME_ROOT=str(RUNTIME), FC_DATA_ROOT=str(BASE),
                      FC_MV_MATRICES=str(RUNTIME/'ops/task23/radius10-b98c841/matrices'),
                      FC_SCALE_RUN=str(RUNTIME/'runs/task21'), FC_CONFIRM_RUN=str(RUNTIME/'runs/task22'),
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(p) for p in (TRAIN, TRAIN/'deps-2216', RUNTIME/'runs/arch25/code', RUNTIME/'runs/nov24_grid/code',
                      *(RUNTIME/'ops'/p for p in ('task29','task22','task21','task27/repo/scripts/infra27',
                      'task27/repo/src/fcfoundation')), RUNTIME/'runs/arch25/ext', RUNTIME/'ops/task31',
                      RUNTIME/'ops/task32', RUNTIME/'ops/task23/radius10-b98c841', RUNTIME/'repo/scripts',
                      RUNTIME/'repo/src', BASE/'gps_baseline_v1_gpu_20261117/deps', BASE/'project_20261111/vendor')]
    os.chdir(BASE / 'task18_preflight_673aac7')
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def bind(job, arm, preflight):
    import torch
    import dev20_features as f
    from school_v2_probes import make_model
    from v2_model import legacy
    for filename, signed in [('manifest.json', MANIFEST), ('manifest_receipt.json', RECEIPT)]:
        source = TASK6/'dev20-heads'/filename
        require(digest(source) == signed, 'School development manifest changed')
        output = job / filename
        if not output.exists():
            # A hard link preserves original bytes and is never written by this worker.
            os.link(source, output)
        require(digest(output) == signed, 'Output manifest changed')
    dest = location(arm, preflight)
    epochs, steps = (2, 2) if preflight else (20, 4660)
    last = dest / f'epoch_{epochs:03}.pt'
    sha = digest(last)
    require(os.path.samefile(last, dest/'last.pt') or sha == digest(dest/'last.pt'), 'Final checkpoint differs from last')
    done = read(dest/'done.json')
    cfg = done['config']
    require(digest(TRAIN/'numeric.sha256') == TRAIN_PACKAGE, 'School numerical package changed')
    registered = {name: value for value, name in (line.split() for line in (TRAIN/'numeric.sha256').read_text().splitlines())}
    signed = {name: registered[name] for name in MODULES}
    expected = dict(arm=arm, batch=16, weight=.1, seed=11, split=f.CLEAN_SHA, source=signed, epochs=epochs,
                    cohort='design-clean', available_smoke=False)
    require(cfg == expected and done == dict(epoch=epochs, updates=steps, config=cfg), 'Wrong arm, recipe, or completion')
    require(all(digest(TRAIN/name) == val for name,val in signed.items()), 'Training dependency changed')
    state = torch.load(last, map_location='cpu', weights_only=False, mmap=True)
    require(state['config'] == cfg and (state['epoch'],state['step']) == (epochs,steps) and
            state['history'] == read(dest/'metrics.json') and len(state['history']) == epochs and
            state['history'][-1]['updates'] == steps, 'Final checkpoint, metrics and done mismatch')
    model = make_model(arm)
    model.load_state_dict(state['model'], strict=True)
    model.eval().requires_grad_(False)
    require(len(model.layers) == (1 if arm == 'pretrain-1L' else 2), 'Unexpected encoder depth')
    f.ARM, f.E20_SHA, f.RUNTIME, f.ORIGINAL = arm, sha, RUNTIME, TASK6
    f.MAP_DIR = RUNTIME/'runs/arch25/task5/a0/whole-AAL116-1'
    require(legacy.BASE/'task5/a0/whole-AAL116-1' == f.MAP_DIR, 'Forward path did not use verified maps')
    # Reuse the original extraction exactly, supplying the strictly loaded school checkpoint.
    f.checkpoint = lambda: (model, cfg)
    contract = dict(arm=arm, phase='smoke_E2' if preflight else 'formal_E20', steps=steps,
                    epochs=epochs, checkpoint_sha256=sha, done_sha256=digest(dest/'done.json'),
                    package_sha256=TRAIN_PACKAGE, training_sources=signed, manifest_sha256=MANIFEST,
                    development_sha256=f.DEV_SHA, index_sha256=f.INDEX_SHA, device='cpu', torch_threads=2,
                    sources={p: digest(CODE/p) for p in ('school_e20_readouts.py','dev20_features.py','dev20_h1.py')})
    receipt = job/('preflight-binding.json' if preflight else 'e20-binding.json')
    if receipt.exists(): require(read(receipt) == contract, 'Output already belongs to another checkpoint or code')
    else: write(receipt, contract)
    return f


def verify(job, task, smoke, h, records, checkpoint):
    dest = job/('smoke-results' if smoke else 'results')/task
    done = read(dest/'done.json')
    require(done['model'] == h.MODEL and done['task'] == task and done['smoke'] is smoke and
            done['manifest_sha256'] == MANIFEST and done['n_people'] == len(records) and
            done['n_views'] == sum(len(r['atlases']) for r in records) and done['script_sha256'] == digest(CODE/'dev20_h1.py') and
            done['aggregate_sha256'] == digest(dest/'aggregate.csv'), 'Invalid completed H1 receipt')
    require(read(job/'feature-status'/(task+'-binding.json'))['checkpoint_sha256'] == checkpoint, 'Wrong feature checkpoint')
    with (dest/'aggregate.csv').open() as f:
        summary = list(csv.DictReader(f))
    require(len(summary) == 2 and {s['fusion'] for s in summary} == {'P','R'} and
            all(s['folds']=='5' and int(s['n'])==len(records) for s in summary), 'Incomplete P/R aggregate')
    expected = {r['key']:(r['fold'], r['y']) for r in records}
    by_fusion = {'P':{}, 'R':{}}
    with (dest/'private/predictions.csv').open() as f:
        for row in csv.DictReader(f):
            if row['source'] == 'outer_test':
                ledger = by_fusion[row['fusion']]
                require(row['person'] not in ledger and 0 <= float(row['probability']) <= 1, 'Invalid private probability')
                ledger[row['person']] = (int(row['fold']), int(row['y']))
    require(all(values == expected for values in by_fusion.values()), 'Held-out participant/fold/label mismatch')
    return dict(people=len(records), views=done['n_views'], fold_rows=len(summary)*5,
                bank_sha256=done['bank_sha256'], aggregate_sha256=done['aggregate_sha256'])


def process(arm, preflight):
    runtime()
    import dev20_h1 as h
    job = (ROOT/'preflight' if preflight else ROOT) / arm
    for folder in ('ops','feature-status','coverage','features'):
        (job/folder).mkdir(mode=0o700, exist_ok=True, parents=True)
    f = bind(job, arm, preflight)
    h.MODEL = f"V2-{arm}-{'E2-smoke' if preflight else 'E20'}/AAL116-filled/H1"
    outcome = {}
    for task in TASKS:
        stage = 'source'
        try:
            all_rows, maps = f.approved_rows(job, task)
            for smoke in ([True] if preflight else [True,False]):
                manifest, records = h.roster(job, task, smoke)
                dest = job/('smoke-results' if smoke else 'results')/task
                stage = ('smoke_' if smoke else 'full_') + 'verify'
                if not (dest/'done.json').is_file():
                    chosen = {r['key'] for r in records}
                    rows = [r for r in all_rows if r['dataset']+'/'+r['id'] in chosen]
                    stage = ('smoke_' if smoke else 'full_') + 'extract'
                    write(job/'ops'/f'{task}.json', dict(state='running',stage=stage))
                    f.extract(job, task, rows, all_rows, maps)
                    stage = ('smoke_' if smoke else 'full_') + 'fit'
                    write(job/'ops'/f'{task}.json', dict(state='running',stage=stage))
                    dest.mkdir(parents=True, exist_ok=True)
                    with (dest/'worker.lock').open('a') as lock, h.threadpool_limits(limits=2):
                        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                        h.run(job, task, smoke, dest, manifest, records, 2)
                outcome[task] = dict(state='complete', **verify(job,task,smoke,h,records,f.E20_SHA))
            write(job/'ops'/f'{task}.json', outcome[task])
        except Exception as exc:
            import traceback
            traceback.print_exc()
            outcome[task] = dict(state='failed',stage=stage,error=repr(exc))
            write(job/'ops'/f'{task}.json', outcome[task])
    success = all(row['state']=='complete' for row in outcome.values())
    write(job/'ops/status.json', dict(state='complete' if success else 'partial_failure', tasks=outcome,
                                     checkpoint_sha256=f.E20_SHA, finished_unix=time.time()))
    return 0 if success else 1


def lane(arm):
    ops = ROOT/arm/'ops'; ops.mkdir(mode=0o700, exist_ok=True, parents=True)
    with (ops/'queue.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return 0
        def status(phase, **extra):
            write(ops/'lane-status.json',dict(phase=phase,arm=arm,supervisor_pid=os.getpid(),timestamp=time.time(),**extra))
        try:
            for preflight in (True,False):
                phase = 'E2_preflight' if preflight else 'E20_H1'
                ck = location(arm, preflight)
                status('waiting_'+phase,training_dir=str(ck))
                while not (ck/'done.json').exists():
                    failed = TRAIN/'ops'/arm/'failed.json'
                    if failed.is_file(): raise RuntimeError('Upstream failed: '+str(failed))
                    time.sleep(30)
                status('waiting_cpu_slot',stage=phase)
                with (ROOT/'cpu-slot.lock').open('a') as cpu, (ops/(phase+'.log')).open('a') as log:
                    fcntl.flock(cpu,fcntl.LOCK_EX)
                    status('running',stage=phase)
                    cmd=[sys.executable,'-Bu',str(Path(__file__).resolve()),'process',arm]
                    if preflight: cmd.append('--preflight')
                    result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,pass_fds=(cpu.fileno(),lock.fileno()))
                if result.returncode:
                    if preflight:
                        # Keep E2 diagnostic failures for review; E20 has independent task-specific gates.
                        write(ops/'preflight-failure.json', dict(stage=phase,log=str(ops/(phase+'.log')),rc=result.returncode))
                    else:
                        raise RuntimeError(f'{phase} returned {result.returncode}; see arm and disease receipts')
            status('complete')
            return 0
        except Exception as exc:
            status('failed',error=repr(exc)); raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['lane','process']); parser.add_argument('arm',choices=ARMS)
    parser.add_argument('--preflight',action='store_true'); args=parser.parse_args()
    os.umask(0o077)
    sys.exit(lane(args.arm) if args.action=='lane' else process(args.arm,args.preflight))
