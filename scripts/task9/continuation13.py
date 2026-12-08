"""Task 13 optional dispatch decisions from aggregate, same-cohort receipts."""

import json
import time
from pathlib import Path

D = Path(__file__).resolve().parent
ID_REPLICAS = ("ID1a-s12", "ID1a-s13", "ID1a-1L", "ID1b-s12", "ID1b-s13", "ID1-hard")
CONDITIONAL = (*ID_REPLICAS, "TG1-tgt-B", "TG1-both-B", "C2-s14")


def read(relative):
    try:
        return json.loads((D / relative).read_bytes())
    except FileNotFoundError:
        return {}


def identity_top1(row):
    return (row["same"]["all"]["top1"] + 4 * row["cross"]["all"]["top1"]) / 5


def complete(job):
    return (D / "eval" / job / "complete.json").is_file()


def c2_replay_evidence():
    official = read("eval/C2-s13/complete.json")
    original = read("eval/C2-s13/reconstruction.json")
    replay = read("eval/C2-s13-replay-e20/replay.json")
    rerun = read("eval/C2-s13-replay-e20/reconstruction.json")
    best = read("eval/C2-s13-replay-best/reconstruction.json")
    done = read("jobs/C2-s13/train/done.json")
    curve = read("jobs/C2-s13/train/metrics.json")
    if not all((official, original, replay, rerun, best, done, curve)):
        return {}
    probes = [json.loads(p.read_bytes()) for p in (D / "jobs/C2-s13/train").glob("probe-*.json")]
    min_sd = min((p["prediction_sd"] for p in probes if p["finite"]), default=0)
    finite = bool(probes) and all(p["finite"] for p in probes)
    same_rest = abs(original["rest"] - rerun["rest"]) <= 1e-8
    same_mse = abs(original["mse"] - rerun["mse"]) <= 1e-10
    verified = (official["sha"] == replay["sha"] and done["epoch"] == replay["epoch"] == 20
                and done["updates"] == 4660 and same_rest and same_mse and finite and min_sd >= .01
                and not (D / "jobs/C2-s13/train/status.json").exists() and not any(r["spike"] for r in curve))
    return dict(verified_real_run=verified, original_rest=original["rest"], repeated_rest=rerun["rest"],
                best_rest=best["rest"], original_mse=original["mse"], repeated_mse=rerun["mse"],
                best_mse=best["mse"], e3_val_mse=curve[2]["val_recon"], e4_val_mse=curve[3]["val_recon"],
                probe_min_sd=min_sd, e20_sha=replay["sha"], replay_entry_sha=replay["entry_sha"])


def decisions():
    status = {}

    def record(job, state, rule, **evidence):
        status[job] = {"owner": "autodl", "state": state, "rule": rule, "evidence": evidence}

    def record_all(jobs, state, rule, **evidence):
        for job in jobs:
            record(job, state, rule, **evidence)

    a = read("eval/ID1a/reconstruction.json")
    c = read("eval/C2/reconstruction.json")
    identity_a = read("id13-v2/ID1a.json")
    identity_c = read("id13-v2/C2.json")
    curve = read("jobs/ID1a/train/metrics.json")
    a_rule = "ID1a REST2 ≥ C2-s11，25 对等权双向 top-1 > C2-s11，InfoNCE 前三轮未饱和"
    a_pass = False
    if complete("ID1a") and a and c and identity_a and identity_c and len(curve) == 20:
        loss = [r["infonce_unweighted"] for r in curve]
        # A continued, observed decline after E3 establishes that E3 was not a plateau.
        not_saturated = loss[2] > loss[-1] and loss[0] > loss[2]
        a_pass = a["rest"] >= c["rest"] and identity_top1(identity_a) > identity_top1(identity_c) and not_saturated
        gains = {t: read(f"eval/ID1a/{t}.json")["auc"] - read(f"eval/C2/{t}.json")["auc"]
                 for t in ("asd", "adhd", "ucla")}
        record_all(ID_REPLICAS[:2], "pass" if a_pass else "fail", a_rule,
                   rest=[a["rest"], c["rest"]], top1=[identity_top1(identity_a), identity_top1(identity_c)],
                   infonce_e1_e3_e20=[loss[0], loss[2], loss[-1]], auc_gain=gains,
                   strong_success=a_pass and sum(v >= .01 for v in gains.values()) >= 2)
    else:
        record_all(ID_REPLICAS[:2], "waiting", a_rule, E20_readout=complete("ID1a"), identity=bool(identity_a))
    depth_rule = "ID1a 有效，C3ns-s12 REST2 ≥ C3 − 2 点，且三病 AUROC 均 ≥ B11 − 0.01"
    if complete("C3ns-s12"):
        depth = read("eval/C3ns-s12/reconstruction.json")["rest"]
        base = read("eval/C3/reconstruction.json")["rest"]
        gains = {t: read(f"eval/C3ns-s12/{t}.json")["auc"] - read(f"eval/B11/{t}.json")["auc"]
                 for t in ("asd", "adhd", "ucla")}
        passed = depth >= base - 2 and min(gains.values()) >= -.01
        depth_state = "pass" if a_pass and passed else "fail" if not passed else status["ID1a-s12"]["state"]
        record("ID1a-1L", depth_state, depth_rule, ID1a=status["ID1a-s12"]["state"],
               rest=[depth, base], auc_gain=gains, w6_pass=passed)
    else:
        record("ID1a-1L", "waiting", depth_rule, ID1a=status["ID1a-s12"]["state"], E20_readout=False)

    b_rule = "ID1b 相对 ID1a 的 REST2 或双向认人 top-1 增量为正且 95% 区间下界大于零"
    b_controls = read("../task10a/ID1b-E20-controls.json").get("ID1a", {})
    b_identity = read("id13-v2/ID1b.json").get("identity_paired", {}).get("ID1a", {})
    b_pairs = b_identity.get("overall")
    if complete("ID1b") and b_controls and b_pairs:
        rest = b_controls["rest_difference_pp"]
        b_pass = rest[1] > 0 or b_pairs[1] > 0
        record_all(ID_REPLICAS[3:5], "pass" if b_pass else "fail", b_rule, rest=rest, top1=b_pairs)
        replicas_finished = all(complete(job) or read(f"jobs/{job}/failed.json")
                                or read(f"jobs/{job}/train/status.json") for job in ID_REPLICAS[3:5])
        record("ID1-hard", "pass" if b_pass and replicas_finished else "waiting" if b_pass else "fail",
               b_rule + "，在两复种终态后", rest=rest, top1=b_pairs, replicas_finished=replicas_finished)
    else:
        record_all(ID_REPLICAS[3:], "waiting", b_rule, E20_readout=complete("ID1b"), paired_identity=bool(b_pairs))

    tg_rule = "Higham 排除回执齐全、TG0 数值过线、目标打乱、线性 oracle 与遮挡置零全部通过"
    higham = read("tg1-higham-audit/summary.json")
    tg = read("tg1-higham-audit/leakage-checks.json")
    source = read("tg0-lw/admission.json")
    tests = ("target_shuffle", "linear_oracle", "masked_zero")
    tg_pass = higham.get("affected_views") == 36 and source.get("TG0_pass") is True and all(tg.get(k) is True for k in tests)
    tg_state = "pass" if tg_pass else "fail" if any(tg.get(k) is False for k in tests) else "waiting"
    record("TG1-tgt-B", tg_state, tg_rule, corrected=higham.get("accepted_views"),
           excluded=higham.get("excluded_people"), **{k: tg.get(k) for k in tests})
    record("TG1-both-B", "waiting" if tg_state=="pass" and not complete("TG1-tgt-B") else tg_state,
           tg_rule + "，并在 TG1-tgt-B 后", tgt=tg_state, tgt_E20=complete("TG1-tgt-B"))
    audit = c2_replay_evidence()
    c2_ok = audit.get("verified_real_run") is True
    record("C2-s14", "pass" if c2_ok else "fail" if audit else "waiting", "C2-s13 E20 同入口复算，核实训练轨迹和保护，无评估故障",
           **audit)
    return status


def refresh():
    status = decisions()
    previous = read("continuation13.json")
    if status == previous.get("jobs"):
        return status
    path = D / "continuation13.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"time": time.time(), "jobs": status}, ensure_ascii=False))
    tmp.replace(path)
    with (D / "continuation13-events.jsonl").open("a") as log:
        for job, value in status.items():
            if value != previous.get("jobs", {}).get(job):
                log.write(json.dumps(dict(time=time.time(), job=job, **value), ensure_ascii=False) + "\n")
    return status


if __name__ == "__main__":
    print(json.dumps(refresh(), ensure_ascii=False))
