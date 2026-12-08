"""Only the released, same-architecture comparison is automatically dispatchable."""
from pathlib import Path

Q = Path(__file__).resolve().parents[2]
JOBS = ('FM14-ucla','FM14-adhd','FM14-asd')


def eligible(tag):
    return tag in JOBS and (Q/'task22/results/fm14-feasibility-published.json').is_file() and (
        Q/'jobs'/tag/'smoke/restore-verified.json').is_file()
