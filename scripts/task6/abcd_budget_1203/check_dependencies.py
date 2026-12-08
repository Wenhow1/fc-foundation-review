"""Exercise predecessor failure handling without launching or modifying any registered job."""
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from budget_dependencies import decision, facts, locked


def main():
    checks={}
    with TemporaryDirectory() as tmp:
        runs=Path(tmp)
        root=runs/'depth'
        arm='full'
        folder=root/'train/design-region-v1/design-clean/full-b16-w0.1'
        ops=root/'ops'
        folder.mkdir(parents=True)
        (ops/arm).mkdir(parents=True)
        (ops/'queue.lock').touch()
        (ops/'state.json').write_text('{"stage":"training"}')
        lane=ops/arm/'state.json'
        lane.write_text('{"stage":"train"}')
        owner=(ops/'queue.lock').open('rb')
        fcntl.flock(owner,fcntl.LOCK_EX)
        def get(argv=None):
            return facts(folder,arm,argv or {},'reference')
        def expect(name,phase,observations,want,info=None):
            outcome,_=decision(info or get(),phase,observations)
            assert outcome==want,(name,outcome,want)
            checks[name]=outcome
        assert locked(ops/'queue.lock')
        expect('healthy_supervisor','training',2,'waiting')
        lane.write_text('{"stage":"failed","error":"training process exited nonzero"}')
        with (folder/'run.lock').open('a') as worker:
            fcntl.flock(worker,fcntl.LOCK_EX)
            expect('failure_marker_but_training_lock_held','training',2,'waiting')
        argv={123:['python',str(root/'v2_device.py'),'train','--arm','full']}
        expect('failure_marker_but_live_registered_GPU_worker','training',2,'waiting',get(argv))
        expect('failed_arm_other_arm_still_running','training',2,'released_after_failure')
        lane.write_text('{"stage":"admission_failed"}')
        expect('admission_failed','readout',1,'released_after_failure')
        lane.write_text('{"stage":"stopped_at_400"}')
        expect('stability_gate_stopped','training',1,'released_after_failure')
        lane.write_text('{"stage":"train"}')
        owner.close()
        expect('abandoned_first_observation','training',1,'waiting')
        expect('abandoned_two_consistent_observations','training',2,'released_after_abandonment')
        (ops/'state.json').write_text('{"stage":"queue_failed","error":"dispatcher failed"}')
        expect('failed_enclosing_supervisor','training',1,'released_after_failure')
        (ops/'state.json').write_text('{"stage":"training"}')
        (folder/'done.json').write_text(json.dumps(dict(epoch=20,updates=4660,config=dict(arm=arm,split='reference'))))
        (folder/'epoch_020.pt').touch()
        job_ops=runs/'task6-dev20-base1e-4-2L/ops'
        job_ops.mkdir(parents=True)
        (job_ops/'status.json').write_text('{"state":"failed","error":"H1 terminated"}')
        expect('training_complete_then_H1_failed','training',2,'complete')
        expect('CPU_window_released_on_H1_failure','readout',2,'released_after_failure')
        read_argv={234:['python','dev20_h1.py','--job',str(job_ops.parent)]}
        expect('CPU_failure_marker_but_orphan_readout_still_running','readout',2,'waiting',get(read_argv))
    print(json.dumps(checks,sort_keys=True))


if __name__=='__main__':
    main()
