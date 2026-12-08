"""Replay V2 atlas choices from the signed design roster, without reading FC values."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def signed(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected metadata version for {path.name}")
    return json.loads(data)


def main():
    project = Path("/root/autodl-tmp/fc")
    people = signed(project / "runs/task6/split-design/Clean.json",
                    "26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331")["people"]
    index = signed(project / "data/task21_scale/v21/index.private.json",
                   "eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6")
    rows = {r["dataset"] + "/" + r["id"]: r for r in index}
    counts, combinations, missed = Counter(), defaultdict(list), Counter()
    for person in people:
        row = rows[person]
        atlases = list(row["atlases"])
        # scale21.data.views yields the optional ADNI2 atlas after the parent views.
        if "additional" in row:
            assert row["dataset"] == "ADNI2" and "AAL116sphere" not in atlases
            atlases.append("AAL116sphere")
        size = len(atlases)
        assert size and len(set(atlases)) == size
        counts[size] += 1
        seen, pairs = set(), set()
        for epoch in range(1, 21):
            raw = json.dumps((11, person, epoch, "pair")).encode()
            seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % 2**32
            order = np.random.RandomState(seed).permutation(size)
            a, b = int(order[0]), int(order[1] if size > 1 else order[0])
            pairs.add(tuple(sorted((a, b))))
            seen.update((a, b))
        combinations[size].append(len(pairs))
        missed[size] += (len(seen) < size)
    print(json.dumps({
        "people": len(people), "epochs": 20, "seed": 11, "actual_atlas_counts": counts,
        "all_views_per_epoch": sum(n * c for n, c in counts.items()),
        "paired_views_per_epoch": len(people) * 2,
        "people_by_view_count": {
            n: {"missed_any_atlas": missed[n], "mean_distinct_pairs": np.mean(values),
                "min_distinct_pairs": min(values), "max_distinct_pairs": max(values),
                "covered_every_pair": sum(k == max(1, n * (n - 1) // 2) for k in values)}
            for n, values in sorted(combinations.items())}
    }, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
