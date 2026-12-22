"""Plots the correlation matrices of the BSM2 influent and of generated data, as shown in the README.

This script needs `matplotlib` and the file `dyninfluent_bsm2.csv` of BSM2-Python:
https://github.com/fau-evt/bsm2-python/tree/main/src/bsm2_python/data

Usage: python plot_correlation.py dyninfluent_bsm2.csv correlation_matrix.png
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from asm1_influent_generator import COLUMN_NAMES, ASM1Generator

# All other components are constant, so that they have no correlation
COMPONENTS = ['SI', 'SS', 'XI', 'XS', 'XBH', 'SNH', 'SND', 'XND', 'TSS', 'Q', 'TEMP']
N_SAMPLES = 500
INK, SECONDARY_INK = '#191919', '#666666'


def plot(bsm2_file: str, target: str):
    bsm2 = np.loadtxt(bsm2_file, delimiter=',')[:, [COLUMN_NAMES.index(c) for c in COMPONENTS]]
    synthetic = ASM1Generator(seed=0).generate(N_SAMPLES, components=COMPONENTS)[:, :, 1:]
    corr_bsm2 = np.corrcoef(bsm2, rowvar=False)
    corr_synthetic = np.corrcoef(synthetic.reshape(-1, len(COMPONENTS)), rowvar=False)

    upper = np.triu_indices(len(COMPONENTS), 1)
    difference = np.abs(corr_synthetic - corr_bsm2)[upper]
    print(f'Absolute difference: mean {difference.mean():.3f}, max {difference.max():.3f}')
    for i in np.argsort(-difference)[:5]:
        row, col = upper[0][i], upper[1][i]
        print(COMPONENTS[row], COMPONENTS[col], corr_bsm2[row, col].round(2), corr_synthetic[row, col].round(2))

    colors = ['#184f95', '#2a78d6', '#9ec5f4', '#f0efec', '#f3b0ad', '#e34948', '#a32627']
    cmap = LinearSegmentedColormap.from_list('diverging', colors)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), layout='constrained', facecolor='white')
    ticks = range(len(COMPONENTS))
    panels = ((corr_bsm2, 'BSM2 influent (609 days)'), (corr_synthetic, f'Synthetic data ({N_SAMPLES} × 50 days)'))
    for ax, (corr, title) in zip(axes, panels):
        image = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
        ax.set_title(title, loc='left', fontsize=14, fontweight='bold', color=INK, pad=10)
        ax.set_xticks(ticks, COMPONENTS)
        ax.set_yticks(ticks, COMPONENTS)
        ax.set_xticks(np.arange(len(COMPONENTS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(COMPONENTS) + 1) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(which='both', length=0, colors=SECONDARY_INK, labelsize=10.5)
        ax.spines[:].set_visible(False)
        for row in ticks:
            for col in ticks:
                value = corr[row, col]
                color = 'white' if abs(value) > 0.62 else INK
                text = f'{value:.2f}'.replace('-', '−')
                ax.text(col, row, text, ha='center', va='center', fontsize=10, color=color)
    colorbar = fig.colorbar(image, ax=axes, orientation='horizontal', shrink=0.5, aspect=45, pad=0.03)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, colors=SECONDARY_INK)
    colorbar.set_label('Pearson correlation', color=SECONDARY_INK)
    fig.savefig(target, dpi=150)


if __name__ == '__main__':
    plot(sys.argv[1], sys.argv[2])
