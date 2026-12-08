"""School entrypoint using the task-23 archive with its two checkpoint hash checks."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root.parent/"task23_multiview_fine/ops"))
from archive23 import main
main(root,("H1","H2"),"/root/autodl-tmp/fc/runs/task29_hard")
