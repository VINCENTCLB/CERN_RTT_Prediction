"""Small Firefly supervised preprocessing and model smoke test."""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import torch

if __package__:
    from .mlp_baseline import MLP, metrics
    from .pilot_data import PilotFeatures, PilotSampler
else:
    from mlp_baseline import MLP, metrics
    from pilot_data import PilotFeatures, PilotSampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-size', type=int, default=10000)
    p.add_argument('--validation-size', type=int, default=2000)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.output == args.dataset_dir or args.dataset_dir in args.output.parents:
        p.error('Choose an output file outside the original dataset directory.')
    if args.train_size < 2 or args.validation_size < 1 or args.epochs < 1:
        p.error('Use at least 2 training rows, 1 validation row and 1 epoch.')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute("SET threads = 4")
    con.execute("SET memory_limit = '2GB'")
    splits = json.loads((args.dataset_dir / 'splits.json').read_text())
    manifest = json.loads((args.dataset_dir / 'manifest.json').read_text())
    data = args.dataset_dir / 'flows.parquet'
    sampler = PilotSampler(con, data, splits)
    print('Selecting train sample...', flush=True)
    tr = sampler.sample('train', args.train_size, args.seed)
    print('Selecting validation sample...', flush=True)
    va = sampler.sample('validation', args.validation_size, args.seed)
    con.close()
    if len(tr) < 2 or len(va) < 1:
        raise ValueError('Too few eligible records for this pilot.')
    features = PilotFeatures(tr)
    X = features.transform(tr)
    V = features.transform(va)
    y = tr['delta_rtt'].to_numpy(dtype=np.float64)
    vy = va['delta_rtt'].to_numpy(dtype=np.float64)
    model = MLP(X.shape[1])
    model.fit(X, y, args.epochs, args.seed)
    pred = model.predict(V)
    center = model.center
    out = {'dataset_version': manifest['dataset_version'], 'sampling': 'DuckDB hash(flow_id, flow_start, seed), ordered ascending within eligible split',
           'seed': args.seed, 'train_rows': len(tr), 'validation_rows': len(va),
           'training_eligibility': 'start <= train cutoff and end <= train cutoff, end_rtt != 0',
           'validation_eligibility': 'train cutoff < start <= validation cutoff and end <= validation cutoff, end_rtt != 0',
           'inputs': ['start_rtt (signed log)', 'UTC hour sin/cos', 'UTC day sin/cos', 'application', 'experiment', 'activity', 'IP version'],
           'assumption': 'Predict after start_rtt and selected start context have arrived; verify availability and RTT units.',
           'target': 'delta_rtt, original source units',
           'models': {'zero_change': metrics(vy, np.zeros(len(vy))),
                      'training_median': metrics(vy, np.full(len(vy), center)),
                      'small_supervised_mlp': metrics(vy, pred)},
           'settings': {'hidden': 32, 'epochs': args.epochs, 'batch_size': 256, 'loss': 'SmoothL1 on train-median/IQR scaled target',
                        'torch': torch.__version__, 'duckdb': duckdb.__version__, 'numpy': np.__version__},
           'limitation': 'Pipeline smoke test only; not JEPA or a model comparison conclusion. The test partition was not queried.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
