import sys
from pathlib import Path
import readout45
if __name__=='__main__':
    readout45.run('D1024-2L',sys.argv[1:],features_out=Path('/root/fc-rebuildable-readouts/cgrid30'))
