"""Pick one DQN and one PPO checkpoint by validation score only; list every candidate."""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='v2', help='output name'); ap.add_argument('--include', nargs='*', default=[], help='further checkpoint tags to consider'); args = ap.parse_args(); tag = args.tag
ROOT = Path(__file__).resolve().parents[1]; out = {'ppo_mode': 'argmax', 'rule': 'best validation clean reach, then reach, then return, on the validation seeds named in each checkpoint JSON', 'candidates': {}}
for kind in ('dqn', 'ppo'):
    c = {str(p.with_suffix('.npz').relative_to(ROOT)): json.loads(p.read_text())['selected'] for p in sorted(q for t in (tag, *args.include) for q in (ROOT/'models').glob(f'{kind}_{t}_seed_*.json'))}
    out['candidates'][kind] = c; out[f'{kind}_model'] = max(c, key=lambda k: (c[k]['val_clean'], c[k]['val_reach'], c[k]['val_return']))
(ROOT/f'models/selected_{tag}.json').write_text(json.dumps(out, indent=2)+'\n'); print(json.dumps(out, indent=1))
