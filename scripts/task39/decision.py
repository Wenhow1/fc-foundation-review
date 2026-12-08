"""Apply the frozen decision once the 37 diagnostics and five 38 probes exist."""
import argparse
import json
from pathlib import Path
import score38


def decision(root,reference):
    from materials import verify_bank
    verify_bank(root/"bank")
    a = str((root/"K1").resolve())
    b = str((root/"K1P").resolve())
    k0 = str(reference.resolve())
    baseline = score38.compare(a,k0)
    permuted = score38.compare(a,b)
    passes = dict(mean_auroc=baseline["mean_gain"]>=0, two_paired=baseline["positive_CI"]>=2,
                  rest2=baseline["REST2_pp"]>=-.5, permutation=permuted["mean_gain"]>0)
    for comparison in (baseline,permuted):
        comparison["seen_pair_top1_gain_descriptive"] = comparison.pop("top1_gain")
    heldout={}
    for arm in ("K1","K1P"):
        report=json.loads((root/arm/"heldout_vs_X0.json").read_text())
        retrieval=json.loads((root/arm/"heldout_retrieval.json").read_text())
        assert set(report["paired"])=={"72","217","pooled"} and report["revision"]==1
        assert retrieval["coverage"]["72"]==72 and 0<retrieval["coverage"]["217"]<=217
        heldout[arm]=dict(coverage=retrieval["coverage"],alignment_vs_X0=report["paired"],
                          retrieval_file=arm+"/heldout_retrieval.json")
    return dict(unseen_cross_atlas=heldout,K1_vs_X0=baseline,K1_vs_K1P=permuted,criteria=passes,K1_supported=all(passes.values()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("reference",type=Path)
    args=parser.parse_args()
    (args.root/"decision.json").write_text(json.dumps(decision(args.root,args.reference),indent=2))
