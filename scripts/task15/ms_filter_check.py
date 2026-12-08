"""Secondary sensitivity to the detrending and passband described by the MS authors."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import detrend
from align import match, quantiles


def check(root):
    matches, correlations = [], []
    for person in json.loads((root/'frozen.json').read_text())['MS-A12']:
        source=np.loadtxt(root/(person+'_1.csv'),delimiter=',')
        with np.load(root/(person+'.reference.npz')) as file:
            signal=detrend(file['AAL116'],axis=1)
        frames=signal.shape[1]
        tr={240:2.5,300:2.2}[frames]
        freq=np.fft.rfftfreq(2*frames,d=tr)
        spectrum=np.fft.rfft(np.concatenate((signal,signal[:,::-1]),axis=1))
        spectrum[:,(freq<.009)|(freq>.08)]=0
        filtered=np.fft.irfft(spectrum,n=2*frames)[:,:frames]
        keys,r=match(source,filtered)
        matches.append(tuple(keys))
        correlations.extend(r)
    return dict(full_map_agreement=max(Counter(matches).values()),
                rows_agree_4=sum(max(Counter(c).values())>=4 for c in zip(*matches)),
                matched_r=quantiles(correlations))


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
