"""Preregistered Task 14 queue gates and E20 decision."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
FIRST = ("C3ns-s12-half", "C2-s13-half")
SECOND = ("C3ns-s11-half", "C3ns-s14")
BACKUP = "C3-s14"
REPLICAS = ("C3ns-s13-half", "C3ns-s14-half")
UNCONDITIONAL = ("K1-s12-half", "P0-C-s12-half", "C3-s11-half")
JOBS = (*FIRST, *SECOND, BACKUP, *REPLICAS, *UNCONDITIONAL)
CONTROLS = {
    "C3ns-s12-half": "C3ns-s11",
    "C2-s13-half": "C2",
    "C3ns-s11-half": "C3ns-s11",
}


def read(path):
    return json.loads(path.read_bytes())


def terminal(job):
    root = D / "jobs" / job
    return any((root / name).is_file() for name in ("train/done.json", "train/status.json", "failed.json"))


def dispatched(job):
    return terminal(job) or (D / "jobs" / job / "train/first-lr.json").is_file()


def stability():
    evidence = {}
    for job, control in CONTROLS.items():
        root = D / "jobs" / job
        if any((root / name).is_file() for name in ("train/status.json", "failed.json")):
            # A CPU/VRAM engineering failure is not model instability.
            if (root / "train/status.json").is_file():
                evidence[job] = {"state": "fail", "terminal": read(root / "train/status.json")}
            else:
                evidence[job] = {"state": "engineering_failure", "terminal": read(root / "failed.json")}
            continue
        candidate = D / "eval" / job
        ref = D / "eval" / control
        if not (candidate / "complete.json").is_file():
            evidence[job] = {"state": "pending"}
            continue
        rest = read(candidate / "reconstruction.json")["rest"] - read(ref / "reconstruction.json")["rest"]
        auc = {t: read(candidate / (t + ".json"))["auc"] - read(ref / (t + ".json"))["auc"]
               for t in ("asd", "adhd", "ucla")}
        outcome = "pass" if rest >= -2 and all(x >= -.01 for x in auc.values()) else "fail"
        evidence[job] = {"state": outcome, "control": control, "rest_delta_pp": rest, "auc_delta": auc}
    states = {v["state"] for v in evidence.values()}
    action = ("use_half" if states == {"pass"} else "consider_C3" if "fail" in states
              else "incomplete" if "engineering_failure" in states else "pending")
    return {"decision": action, "evidence": evidence}


def refresh():
    dest = D / "stability14.json"
    status = stability()
    if not dest.exists() or read(dest) != status:
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False))
        tmp.replace(dest)
    return status


def eligible(job):
    if job in FIRST:
        return terminal("P1a05-C-s13") and terminal("P0-C-s13")
    if job in SECOND:
        return all(dispatched(x) for x in FIRST) and terminal("J5-temp")
    if job == BACKUP:
        return all(dispatched(x) for x in FIRST + SECOND)
    decision = D / "stability14.json"
    use_half = decision.is_file() and read(decision)["decision"] == "use_half"
    if job in REPLICAS:
        return dispatched(BACKUP) and use_half
    if job in UNCONDITIONAL:
        earlier = UNCONDITIONAL[:UNCONDITIONAL.index(job)]
        return (dispatched(BACKUP) and all(dispatched(x) for x in earlier)
                and (not use_half or all(dispatched(x) for x in REPLICAS)))
    return False


if __name__ == "__main__":
    print(json.dumps(refresh(), ensure_ascii=False))
