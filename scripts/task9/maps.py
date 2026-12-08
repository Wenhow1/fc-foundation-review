"""Fast H1-cache path for M6; independent score check against the native B11 probabilities."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent;source=(D/'evaluate.py').read_text()
source=source.replace("tag=sys.argv[1]","tag='B11'").replace("dest=D/'eval'/tag","dest=D/'maps'/tag").replace("if not (dest/'reconstruction.json').exists():","if False:").replace("for task in ('ucla','asd','adhd'):","for task in ('ucla','asd'):")
needle="r,s=lookup[keys[i]];at,fc,xyz="
source=source.replace(needle,"""r,s=lookup[keys[i]];cache=D.parent/'task7-h/features'/(h.digest(keys[i].encode())+'-'+a+'.npz')
        if cache.is_file() and xs:
            with np.load(cache) as z:xs.append(z['native'].ravel())
            continue
        at,fc,xyz=""")
exec(compile(source,str(D/'evaluate.py'),'exec'))
