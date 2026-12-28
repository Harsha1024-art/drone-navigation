"""Draw report figures from saved CSVs only. No number here is typed by hand."""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'results/figures'; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, INK, MUTED, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'axes.titlelocation': 'left', 'axes.titlesize': 12})
METHODS = ['A*', 'RRT', 'RRT*', 'DQN', 'PPO', 'PPO-guided RRT*']


def read(name):
    with (ROOT/'results'/name).open() as f: return list(csv.DictReader(f))


def rate(rows, **match):
    g = [r for r in rows if all(r[k] == v for k, v in match.items())]; return sum(r['clean_success'] == 'True' for r in g), len(g)


def bars(ax, labels, series, colors):
    """Grouped horizontal bars of clean reaches, each labeled with its count."""
    h = .8/len(series); y = np.arange(len(labels))
    for i, (name, values) in enumerate(series):
        at = y+(i-(len(series)-1)/2)*h; ax.barh(at, [100*k/n if n else 0 for k, n in values], h*.86, color=colors[i], label=name)
        for yy, (k, n) in zip(at, values): ax.text(100*k/n+1.2 if n else 1, yy, f'{k}/{n}', va='center', fontsize=9.5)
    ax.set_yticks(y, labels); ax.tick_params(length=0); ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel('Runs reaching the goal with no contact (%)'); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True); ax.spines['left'].set_visible(False)


def training():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, kind in zip(axes, ('dqn', 'ppo')):
        for color, path in zip((BLUE, ORANGE, AQUA), sorted((ROOT/'results/training').glob(f'{kind}_v2_seed_*.csv'))):
            with path.open() as f: rows = list(csv.DictReader(f))
            ax.plot([int(r['decisions'])/1000 for r in rows], [100*float(r['val_clean']) for r in rows], color=color, lw=2, marker='o', ms=5, label='training seed '+path.stem.split('_')[-1])
        ax.set_title(kind.upper()); ax.set_xlabel('Training decisions (thousands)'); ax.set_ylim(-4, 104); ax.grid(axis='y', color=GRID)
    axes[0].set_ylabel('Validation clean reach (%)'); axes[1].legend(frameon=False, loc='lower right'); fig.savefig(OUT/'training_curves.png'); plt.close(fig)


def replanning():
    rows = read('replanning_test_classical.csv')+read('replanning_test_hybrid.csv'); names = [m for m in METHODS if m not in ('DQN', 'PPO')]
    arms = ['fixed, original margin', 'fixed, wide margin', 'replan, wide margin']; fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars(ax, names, [(a, [rate(rows, arm=a, algorithm=m) for m in names]) for a in arms], (BLUE, ORANGE, AQUA)); ax.legend(frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0, 1)); fig.savefig(OUT/'replanning.png'); plt.close(fig)


def six_methods():
    plan = read('replanning_test_classical.csv')+read('replanning_test_hybrid.csv'); direct = read('v2_policies.csv'); quad = read('v2_vehicle.csv'); starts = read('v2_starts.csv')
    first = lambda m: rate(direct, arm='retrained checkpoint', algorithm=m) if m in ('DQN', 'PPO') else rate(plan, arm='replan, wide margin', algorithm=m)
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    bars(ax, METHODS, [('benchmark start', [first(m) for m in METHODS]), ('random starts', [rate(starts, algorithm=m) for m in METHODS]), ('quadrotor model', [rate(quad, algorithm=m) for m in METHODS])], (BLUE, ORANGE, AQUA))
    ax.legend(frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0, 1)); fig.savefig(OUT/'six_methods.png'); plt.close(fig)


def camera():
    rows = [r for r in read('camera_localization.csv') if r['detected'] == 'True' and int(r['visible_pixels']) >= 25]; names = ['clean', 'half brightness', 'noise 5%', 'noise 10%']
    fig, ax = plt.subplots(figsize=(7.5, 3.4)); med, p90 = ([np.quantile([float(r['error_m']) for r in rows if r['condition'] == n], q) for n in names] for q in (.5, .9)); y = np.arange(len(names))
    ax.hlines(y, med, p90, color=GRID, lw=3)
    for x, c, label, dy in ((med, BLUE, 'median', -.28), (p90, ORANGE, '90th percentile', -.28)):
        ax.scatter(x, y, s=70, color=c, label=label, zorder=3)
        for xx, yy in zip(x, y): ax.text(xx, yy+dy, f'{100*xx:.0f} cm', ha='right' if c == BLUE else 'left', fontsize=9.5)
    ax.set_yticks(y, names); ax.set_ylim(len(names)-.5, -.6); ax.set_xlim(0); ax.set_xlabel('3D position error of accepted camera detections (m)'); ax.legend(frameon=False, loc='upper right'); fig.savefig(OUT/'camera_error.png'); plt.close(fig)


def varied_courses():
    """Round 3: guidance in planning, and all six methods in flight, on generated courses."""
    rows = read('v3_guidance_test.csv'); arms = [('none', 'no guidance', BLUE), ('random', 'random', MUTED), ('goal rule', 'goal rule', AQUA), ('PPO, varied courses', 'PPO', ORANGE)]
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); budgets = ['100', '200', '400']; h = .8/len(arms); y = np.arange(3)
    for i, (arm, label, color) in enumerate(arms):
        v = [[r['found'] == 'True' for r in rows if r['guidance'] == arm and r['budget'] == b] for b in budgets]; at = y+(i-1.5)*h
        ax.barh(at, [100*np.mean(x) for x in v], h*.86, color=color, label=label)
        for yy, x in zip(at, v): ax.text(100*np.mean(x)+1.2, yy, f'{sum(x)}/{len(x)}', va='center', fontsize=9.5)
    ax.set_yticks(y, [f'{b} iterations' for b in budgets]); ax.tick_params(length=0); ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel('Searches that found a route (%)'); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True); ax.spines['left'].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc='lower left', bbox_to_anchor=(0, 1)); fig.savefig(OUT/'v3_guidance.png'); plt.close(fig)
    m = read('v3_methods.csv'); first = lambda k: 'trained on original arena' if k in ('DQN', 'PPO') else 'fixed route'; second = lambda k: 'trained on varied courses' if k in ('DQN', 'PPO') else 'replanned'
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars(ax, METHODS, [('fixed route, or policy from the original arena', [rate(m, arm=first(k), algorithm=k) for k in METHODS]), ('replanned, or policy from varied courses', [rate(m, arm=second(k), algorithm=k) for k in METHODS])], (BLUE, ORANGE))
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1)); fig.savefig(OUT/'v3_six_methods.png'); plt.close(fig)



def avoidance():
    rows = read('v4_avoidance_test.csv'); fig, ax = plt.subplots(figsize=(8.5, 5))
    bars(ax, METHODS, [(label, [rate(rows, arm=arm, algorithm=m) for m in METHODS]) for arm, label in (('original push', 'original push, 0.8 m'), ('static push from 0.5 m', 'static obstacles push from 0.5 m'))], (BLUE, ORANGE))
    ax.legend(frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(0, 1)); fig.savefig(OUT/'v4_avoidance.png'); plt.close(fig)


if __name__ == '__main__':
    for draw in (training, replanning, six_methods, camera, varied_courses, avoidance): draw(); print('drew', draw.__name__)
