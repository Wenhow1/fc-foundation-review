"""Read aggregate CPU evaluation progress without reading participant files."""
from pathlib import Path

base = Path(__file__).resolve().parents[1]
print((base/'status.json').read_text().strip() if (base/'status.json').is_file() else 'preflight')
for family in ('V4', 'V0', 'random'):
    for seed in (11, 12, 13):
        folder = base/'private'/f'{family}_{seed}'
        print(f'{family}_{seed}: {len(list(folder.glob("*/features.json")))}/5 feature sets, '
              f'{len(list(folder.glob("*/fold*.npz")))}/25 tested folds')
