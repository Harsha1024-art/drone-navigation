"""Draw the final-round figures from results/v5_statistics.json and the training logs. No number here is typed by hand."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BLUE, ORANGE, GRID, INK, MUTED, OUT, ROOT, plt
S = json.loads((ROOT/'results/v5_statistics.json').read_text()); METHODS = ('A*', 'RRT', 'RRT*', 'PPO-guided RRT*', 'APF', 'PPO', 'DQN'); PLACES = {'arena': 'Arena', 'kollwitz': 'Neighbourhood', 'kollwitz-busy': 'Neighbourhood, busy'}


def save(fig, name): fig.savefig(OUT/f'v5_{name}.png'); plt.close(fig); print(OUT/f'v5_{name}.png')
def bars(ax, names, rows, title):
    y = np.arange(len(names)); v = [100*d['clean']/d['flights'] for d in rows]; lo, hi = np.transpose([d['clean_interval'] for d in rows]); ax.barh(y, v, .55, color=BLUE)
    ax.errorbar(v, y, xerr=[np.maximum(0, v-lo), np.maximum(0, hi-v)], fmt='none', ecolor=INK, elinewidth=1.1, capsize=3)
    for yy, d in zip(y, rows): ax.text(107, yy, f"{d['clean']}/{d['flights']}", va='center', fontsize=10.5)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 128); ax.set_xticks(range(0, 101, 25)); ax.tick_params(length=0); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True); ax.spines['left'].set_visible(False); ax.set_title(title)


def methods():
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), sharey=True, constrained_layout=True)
    for ax, (e, t) in zip(axes, PLACES.items()): bars(ax, METHODS, [S['methods'][e][m] for m in METHODS], t)
    axes[1].set_xlabel('Missions completed with no contact (%), with 95% interval'); save(fig, 'methods')


def ablation():
    names = {'full system': 'Full system', 'true positions': 'True positions given (upper limit)', 'LiDAR only': 'LiDAR only', 'no prediction': 'No movement prediction', 'no safety check': 'No safety check', 'camera only': 'Camera only'}
    fig, ax = plt.subplots(figsize=(8.6, 3.5), constrained_layout=True); bars(ax, list(names.values()), [S['ablation'][k] for k in names], ''); ax.set_xlabel('A* missions completed with no contact (%), busy neighbourhood, with 95% interval'); save(fig, 'ablation')


def prediction():
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3), sharey=True, constrained_layout=True)
    for ax, (e, t) in zip(axes, PLACES.items()):
        for field, color, name in (('still_rmse_m', ORANGE, 'assume it stays put'), ('kalman_rmse_m', BLUE, 'onboard prediction')):
            v = [S['prediction'][e][f'fusion_moving_{h}s'][field] for h in ('0.5', '1.0', '2.0')]; ax.plot([.5, 1, 2], v, color=color, lw=2, marker='o', ms=7, label=name); ax.annotate(f'{v[-1]:.2f}', (2, v[-1]), xytext=(7, 0), textcoords='offset points', va='center', fontsize=10)
        ax.set_title(t); ax.set_xticks([.5, 1, 2]); ax.set_xlim(.4, 2.25); ax.set_ylim(0, 2.3); ax.grid(axis='y', color=GRID); ax.tick_params(length=0)
    axes[1].set_xlabel('Seconds ahead'); axes[0].set_ylabel('Position error (m, RMS)'); axes[0].legend(frameon=False, loc='upper left'); save(fig, 'prediction')


def speed():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True); key = lambda a: float(a.split()[0])
    for e, color in (('kollwitz', BLUE), ('kollwitz-busy', ORANGE)):
        d = sorted(S['speed'][e].items(), key=lambda q: key(q[0])); x = [key(a) for a, _ in d]
        axes[0].plot(x, [q['energy_j_per_m'] for _, q in d], color=color, lw=2, marker='o', ms=7, label=PLACES[e]); axes[1].plot(x, [100*q['clean']/q['flights'] for _, q in d], color=color, lw=2, marker='o', ms=7, label=PLACES[e])
    axes[0].set_ylabel('Modeled energy per metre (J/m)'); axes[0].set_ylim(0); axes[1].set_ylabel('Completed with no contact (%)'); axes[1].set_ylim(0, 105); axes[1].legend(frameon=False, loc='lower left')
    for ax in axes: ax.set_xlabel('Cruise speed (m/s)'); ax.grid(axis='y', color=GRID); ax.tick_params(length=0)
    save(fig, 'speed')


def training():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True, constrained_layout=True)
    for ax, kind in zip(axes, ('dqn', 'ppo')):
        for color, seed in ((BLUE, 81), (ORANGE, 82)):
            rows = list(csv.DictReader((ROOT/f'results/training/{kind}_v5_seed_{seed}.csv').open())); x = [int(r['decisions'])/1e6 for r in rows]
            for f, style, name in (('val_arena_reach', '-', 'arena'), ('val_city_reach', '--', 'neighbourhood')): ax.plot(x, [100*float(r[f]) for r in rows], style, color=color, lw=2, label=f'seed {seed}, {name}')
        ax.set_title(kind.upper()); ax.set_xlabel('Training decisions (millions)'); ax.set_ylim(-3, 103); ax.grid(axis='y', color=GRID); ax.tick_params(length=0)
    axes[0].set_ylabel('Validation missions reached (%)\nno safety check'); axes[0].legend(frameon=False, loc='upper left', fontsize=9.5); save(fig, 'training')


if __name__ == '__main__': methods(); ablation(); prediction(); speed(); training()
