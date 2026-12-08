"""School-only four-slot ordinary fMRIPrep pool with adoption of running scopes."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

BASE = Path("/data2/project-user/neurostorm_2d/fc_foundation/abide2_fmriprep_admission")
FC = BASE.parent
sys.path.insert(0, str(BASE/"code"))
import prep_only_1127 as prep
from guard import reserve

w = prep.w
EXTRA = BASE/"oom30/private/design-extra.json"
SLICE = "fc-prepworkers.slice"
GIB = 2**30


def new_inputs():
    from prepare import scan_person
    allowed = set(json.loads((FC/"task6/split-2216/Clean.json").read_text())["people"])
    site = json.loads((FC/"task6/split-bni-emc/abide2-site.json").read_text())
    mirror=EXTRA.parent/"raw-mirror"
    extra = {}
    missing = Counter()
    for key, s in site.items():
        if s not in {"SDSU_1","IP_1","TCD_1"} or key not in allowed:
            continue
        number = int(key.split("/")[1])
        row = None
        for top in (w.BIDS/"RawData",w.BIDS/"bides",mirror):
            folder = top/("ABIDEII-"+s)
            if top==mirror and not (mirror/"all-verified").is_file():continue
            for sub in folder.glob("sub-*"):
                if not sub.name[4:].isdigit() or int(sub.name[4:]) != number:
                    continue
                row = scan_person("ABIDE-II",s,folder,sub.name)
                if row and row.get("json"):
                    break
            if row and row.get("json"):
                break
        if not row or not row.get("json"):
            missing[s]+=1
            continue
        assert .3 < float(w.read(Path(row["json"]))["RepetitionTime"]) < 5
        extra[row["person"]] = row
    count = Counter(r["site"] for r in extra.values())
    if count+missing != Counter(SDSU_1=57,IP_1=55,TCD_1=40):
        raise ValueError("Site ledger does not match frozen development participants")
    if EXTRA.exists() and any(extra.get(k)!=v for k,v in w.read(EXTRA).items()):
        raise ValueError("Existing supplemental roster differs")
    w.dump(EXTRA,extra)
    print(json.dumps(dict(verified=count,unresolved=missing)))


def rows():
    old=w.eligible()
    extra=w.read(EXTRA)
    if {r["person"] for r in old} & extra.keys():
        raise ValueError("Duplicate person in supplemental roster")
    return old,extra


def unit_info(unit,field):
    return subprocess.check_output(["systemctl","--user","show",unit,"-p",field,"--value"],text=True).strip()


def running():
    out=subprocess.check_output(["systemctl","--user","list-units","--state=active,activating",
          "--plain","--no-legend","abide2-fmr-*.scope"],text=True)
    current={}
    for line in out.splitlines():
        unit=line.split()[0]
        cmd=shlex.split(unit_info(unit,"Description"))
        who=cmd[cmd.index("--one")+1]
        cpu=cmd[cmd.index("-c",cmd.index("taskset"))+1]
        if cpu in current:
            raise RuntimeError("Duplicate worker CPU slot")
        current[cpu]=(who,unit,int(unit_info(unit,"MemoryMax"))/GIB)
    return current


def pool():
    old,extra=rows()
    base_people={r["person"]:r for r in old}
    all_rows={**base_people,**extra}
    pilots=[r["person"] for r in w.read(w.OLD/"private/pilot.json") if r["dataset"]=="ABIDE-II"]
    order=sorted(base_people,key=lambda p:(0,pilots.index(p)) if p in pilots else (1,p))+sorted(extra)
    lock=(w.RUN/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active=running()
    if any(p not in all_rows for p,u,b in active.values()):
        raise ValueError("Unknown active subject")
    children={}
    cg=Path("/sys/fs/cgroup")/unit_info(SLICE,"ControlGroup").strip("/")
    roster_time=EXTRA.stat().st_mtime_ns
    while True:
        if EXTRA.stat().st_mtime_ns!=roster_time:
            latest=w.read(EXTRA)
            if any(latest.get(k)!=v for k,v in extra.items()):raise ValueError("Active roster changed")
            order.extend(sorted(latest.keys()-extra.keys()))
            all_rows.update(latest);extra=latest;roster_time=EXTRA.stat().st_mtime_ns
        for cpu,(person,unit,budget) in list(active.items()):
            proc=children.get(cpu)
            if proc is not None and proc.poll() is None:
                continue
            if unit_info(unit,"ActiveState") in ("active","activating"):
                continue
            folder=prep.PRIVATE/person
            if not (folder/prep.RECEIPT).exists():
                folder.mkdir(exist_ok=True)
                w.dump(folder/"prep_review.json",dict(reason="worker ended without complete preprocessing receipt",time=time.time()))
            children.pop(cpu,None)
            del active[cpu]
        busy={p for p,u,b in active.values()}
        complete=review=held=0
        profiles={}
        pending=[]
        known=w.known_names()
        for person in order:
            folder=prep.PRIVATE/person
            if person in busy:continue
            if (folder/prep.RECEIPT).exists():
                complete+=1
                if (folder/"resource.json").exists():
                    profiles.setdefault(all_rows[person]["site"],[]).append(w.read(folder/"resource.json"))
            elif (folder/"prep_review.json").exists():review+=1
            elif person not in extra and int(person[4:]) in known:held+=1
            else:pending.append(person)
        avail=int(next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")).split()[1])/2**20
        for person,unit,budget in active.values():
            stat=cg/unit/"memory.stat"
            anon=int(dict(x.split() for x in stat.read_text().splitlines())["anon"])/GIB if stat.exists() else 0
            avail-=max(0,budget-anon)
        for cpu in prep.SLOTS[:4]:
            if not pending or cpu in active:continue
            person=pending[0]; row=all_rows[person]
            budget=w.memory_budget(w.scan_size(row),profiles.get(row["site"],[]))
            if (avail<budget+8 or os.getloadavg()[0]>32 or shutil.disk_usage(BASE).free/GIB<90+15*(1+len(active))
                    or not (BASE/"runtime/oci.ready").exists() or w.installed_license() is None):break
            unit="abide2-fmr-"+os.urandom(12).hex()+".scope"
            cmd=["systemd-run","--user","--slice="+SLICE,"--scope","--quiet","--unit",unit,
                 f"--property=MemoryMax={budget}G","--property=MemorySwapMax=0","nice","-n","15","ionice","-c","3",
                 "taskset","-c",cpu,sys.executable,str(Path(__file__).resolve()),"--one",person]
            children[cpu]=subprocess.Popen(cmd,env=dict(os.environ,FMR_BUDGET_GIB=str(budget)))
            active[cpu]=(person,unit,budget);pending.pop(0);avail-=budget
        w.dump(prep.STATUS,dict(stage="processing" if active else ("waiting_for_resources" if pending else "finished"),
                time=time.strftime("%F %T %z"),eligible=len(order),completed=complete,active=len(active),pending=len(pending),
                held=held,review=review,max_parallel=4,active_budgets_gib=[b for p,u,b in active.values()]))
        if not pending and not active:return
        time.sleep(15)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("--inventory",action="store_true")
    parser.add_argument("--one")
    args=parser.parse_args()
    if args.inventory:
        new_inputs()
    elif args.one:
        reserve(int(os.environ["FMR_BUDGET_GIB"]),"ordinary")
        old,extra=rows()
        if args.one in extra and Path(extra[args.one]["t1"]).is_relative_to(EXTRA.parent/"raw-mirror"):
            w.BIDS=EXTRA.parent/"raw-mirror"
        w.eligible=lambda:old+list(extra.values())
        prep.one(args.one)
    else:
        pool()
