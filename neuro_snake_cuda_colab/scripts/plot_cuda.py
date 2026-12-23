"""Plot actual CSV files produced by cuda_benchmark; never invent timings."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('csv_files', nargs='+', help='CSV files written by cuda_benchmark')
parser.add_argument('--output', default='cuda_comparison.png')
args = parser.parse_args()
records = []
for name in args.csv_files:
    with open(name, newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    by_mode = {row['mode']: row for row in rows}
    if set(by_mode) != {'fused', 'unfused'}:
        raise ValueError(f'{name}: expected fused and unfused rows')
    unfused, fused = by_mode['unfused'], by_mode['fused']
    if unfused['batch'] != fused['batch']:
        raise ValueError(f'{name}: batch sizes differ')
    records.append((int(fused['batch']), float(fused['cpu_forward_ms']),
                    float(unfused['gpu_wall_ms']), float(fused['gpu_wall_ms']),
                    float(fused['unfused_kernel_speedup'])))
records.sort()
fig, (latency, speedup) = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
positions = list(range(len(records)))
width = 0.25
for offset, index, title, color in [(-width, 1, 'CPU forward', '#4c78a8'),
                                     (0, 2, 'GPU unfused wall', '#f58518'),
                                     (width, 3, 'GPU fused wall', '#54a24b')]:
    latency.bar([x + offset for x in positions], [row[index] for row in records], width, label=title, color=color)
latency.set_xticks(positions, [str(row[0]) for row in records])
latency.set(xlabel='Observations per batch', ylabel='Mean milliseconds / batch', title='Forward inference timing')
latency.legend(fontsize=8)
speedup.bar(positions, [row[4] for row in records], color='#b279a2')
speedup.axhline(1, color='#555555', linewidth=1, linestyle='--')
speedup.set_xticks(positions, [str(row[0]) for row in records])
speedup.set(xlabel='Observations per batch', ylabel='Unfused kernel / fused kernel', title='Fusion kernel speedup')
fig.suptitle('CUDA inference comparison (measured CSV data)')
fig.savefig(args.output, dpi=180)
print('Saved', Path(args.output).resolve())
