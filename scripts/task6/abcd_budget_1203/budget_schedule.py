"""Match the 3,717-person reference block size while visiting the larger roster evenly."""
from collections import Counter
import hashlib
import json
import math
import struct

import numpy as np


def roster_blocks(keys, block_size, blocks):
    if not 0 < block_size <= len(keys) or len(keys) != len(set(keys)):
        raise ValueError("Invalid roster/block size")
    stream = []
    for cycle in range(math.ceil(block_size * blocks / len(keys))):
        order = np.random.RandomState(12 + cycle).permutation(len(keys)).tolist()
        partial = len(stream) % block_size
        if partial:
            # A reference block contains distinct people, also when it spans two whole-roster passes.
            seen = set(stream[-partial:])
            head = block_size - partial
            replacements = (j for j in range(head, len(order)) if order[j] not in seen)
            for i in range(head):
                if order[i] in seen:
                    j = next(replacements)
                    order[i], order[j] = order[j], order[i]
        stream.extend(order)
    result = [[keys[i] for i in stream[b*block_size:(b+1)*block_size]] for b in range(blocks)]
    if any(len(set(block)) != block_size for block in result):
        raise ValueError("Repeated person in training block")
    return result


def expected_lr(step, updates_per_block, blocks, batch):
    scale = (step / updates_per_block if step <= updates_per_block else
             .5 * (1 + math.cos(math.pi * (step-updates_per_block) / ((blocks-1)*updates_per_block))))
    return .00025 * batch * scale


def update_signature(hasher, step, size, lr):
    hasher.update(struct.pack("<IId", step, size, lr))


def expected_signature(block, size, batch, blocks):
    n = math.ceil(size / batch)
    h = hashlib.sha256()
    for i, offset in enumerate(range(0, size, batch), 1):
        step = (block-1)*n + i
        update_signature(h, step, min(batch, size-offset), expected_lr(step, n, blocks, batch))
    return h.hexdigest()


def describe(blocks, keys, batch):
    counts = Counter(k for block in blocks for k in block)
    size = len(blocks[0])
    if set(counts) != set(keys) or max(counts.values()) - min(counts.values()) > 1:
        raise ValueError("Roster coverage imbalance")
    return dict(unit="Clean-sized optimizer blocks; not full expanded-roster epochs",
                blocks=len(blocks), people_per_block=size, roster_people=len(keys),
                updates_per_block=math.ceil(size/batch), people_presentations=size*len(blocks),
                distinct_people=len(counts), exposures_per_person={str(n): total for n,total in sorted(Counter(counts.values()).items())},
                abcd_presentations=sum(n for k,n in counts.items() if k.startswith('ABCD/')),
                roster_order_sha256=hashlib.sha256(json.dumps(blocks,separators=(',',':')).encode()).hexdigest(),
                update_signatures=[expected_signature(i, size, batch, len(blocks)) for i in range(1,len(blocks)+1)])
