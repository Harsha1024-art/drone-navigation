"""Copy the best v5 checkpoint of each algorithm, by validation reach and then return."""
import json, shutil
from pathlib import Path
M = Path(__file__).resolve().parents[1]/'models'; out = {'rule': 'highest mean validation reach over arena and boxhagen, then return'}
for k in ('ppo', 'dqn'):
    c = {p.name: json.loads(p.read_text())['selected'] for p in sorted(M.glob(f'{k}_v5_seed_*.json'))}; best = max(c, key=lambda n: (c[n]['val_arena_reach']+c[n]['val_city_reach'], c[n]['val_return'])); shutil.copyfile(M/best.replace('.json', '.npz'), M/f'{k}_v5.npz'); out[k] = {'chosen': best, 'candidates': c}; print(k, best, c[best])
(M/'selected_v5.json').write_text(json.dumps(out, indent=2)+'\n')
