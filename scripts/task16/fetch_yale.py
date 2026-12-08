"""Fetch the fixed replay sample into the server task's private directory."""
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE = Path('/data/data_repo/FC_dataset/individual_standard/A09/source')
BASE = 'https://s3.amazonaws.com/openneuro.org/ds007286/derivatives'


def fetch(job):
    url, path = job
    if path.is_file():
        return
    part = path.with_suffix('.part')
    subprocess.run(['curl', '-fsSL', '--retry', '3', '--max-time', '65', url, '-o', str(part)], check=True)
    part.replace(path)


def main():
    with (SOURCE/'participants.tsv').open() as f:
        approved = sorted(r['participant_id'] for r in csv.DictReader(f, delimiter='\t'))
    assert len(set(approved)) == len(approved) == 410
    jobs = []
    for n in (268, 368):
        for i in range(24):
            person = approved[i * (len(approved)-1) // 23]
            folder = SOURCE / 'derivatives' / f'MC_Shen{n}' / person / 'ses-01/func'
            for fc in sorted(folder.glob(f'*_task-rest_run-*_atlas-shen{n}_desc-bis_matrix.tsv')):
                name = fc.name.replace('_matrix.tsv', '_timeseries.tsv')
                url = f'{BASE}/roimean_Shen{n}/{person}/ses-01/func/{name}'
                jobs.append((url, Path('private')/name))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))


if __name__ == '__main__':
    main()
