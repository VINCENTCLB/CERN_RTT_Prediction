"""Prepare bounded Firefly samples and save train-fitted preprocessing state."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from processing.prepared_files import new_pair_metadata
from experiments.tiny_jepa.streaming_flows import iter_batches, iter_labeled_candidates
from experiments.tiny_jepa.preprocessor import CATEGORICAL_FEATURES, NUMERIC_FEATURES, FlowPreprocessor


FEATURE_SCHEMA = pa.schema([
    ('row_id', pa.int64()), ('x_num', pa.list_(pa.float32(), len(NUMERIC_FEATURES))),
    ('x_cat', pa.list_(pa.int64(), len(CATEGORICAL_FEATURES))),
])
TARGET_SCHEMA = pa.schema([('row_id', pa.int64()), ('y', pa.float64())])


def write_split(root, dataset_dir, prep, split, name, *, supervised, max_rows,
                batch_size, hash_threshold, seed):
    feature_path = root / f'{name}_features.parquet'
    target_path = root / f'{name}_targets.parquet' if supervised else None
    count = 0
    reasons = Counter()
    groups = Counter()
    metadata = new_pair_metadata(name)
    feature_writer = pq.ParquetWriter(feature_path, FEATURE_SCHEMA.with_metadata(metadata))
    target_writer = pq.ParquetWriter(target_path, TARGET_SCHEMA.with_metadata(metadata)) if supervised else None
    try:
        if supervised:
            batches = iter_labeled_candidates(dataset_dir, split, batch_size, max_rows=max_rows,
                                               hash_threshold=hash_threshold, seed=seed)
        else:
            batches = ((records, targets, None, None, None) for records, targets in
                       iter_batches(dataset_dir, split, batch_size, supervised=False,
                                    max_rows=max_rows, hash_threshold=hash_threshold, seed=seed))
        for records, targets, eligibility, src_sites, dst_sites in batches:
            if supervised:
                for record, reason, src, dst in zip(records, eligibility, src_sites, dst_sites):
                    reasons[reason] += 1
                    app = record['meta.application']
                    for side, site in [('src', src), ('dst', dst)]:
                        groups[(side, site is None, '' if site is None else str(site),
                                app is None, '' if app is None else str(app), reason)] += 1
                selected = [i for i, reason in enumerate(eligibility) if reason == 'kept']
                records = [records[i] for i in selected]
                targets = [targets[i] for i in selected]
                if not records:
                    continue
            features = prep.transform(records)
            size = len(records)
            ids = pa.array(np.arange(count, count + size, dtype=np.int64))
            numeric = pa.FixedSizeListArray.from_arrays(pa.array(features['x_num'].reshape(-1)), len(NUMERIC_FEATURES))
            categorical = pa.FixedSizeListArray.from_arrays(pa.array(features['x_cat'].reshape(-1)), len(CATEGORICAL_FEATURES))
            feature_writer.write_table(pa.Table.from_arrays([ids, numeric, categorical], schema=FEATURE_SCHEMA))
            if supervised:
                target_writer.write_table(pa.Table.from_arrays([ids, pa.array(targets, type=pa.float64())], schema=TARGET_SCHEMA))
            count += size
    finally:
        feature_writer.close()
        if target_writer is not None:
            target_writer.close()
    if not count:
        raise ValueError(f'No eligible records for {name}; check the sampling settings.')
    if supervised:
        audit_path = root / f'{name}_eligibility_by_site_application.csv'
        with audit_path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['site_side', 'site_is_null', 'site', 'application_is_null',
                             'application', 'reason', 'rows'])
            for key, value in sorted(groups.items()):
                writer.writerow([*key, value])
        if reasons['kept'] != count or sum(groups.values()) != 2 * sum(reasons.values()):
            raise ValueError(f'Audit counts do not reconcile for {name}')
        return count, {'candidate_rows': sum(reasons.values()), 'reasons': dict(reasons),
                       'site_application_csv': audit_path.name}
    return count, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fit-rows', type=int, default=2048)
    parser.add_argument('--train-rows', type=int, default=2048)
    parser.add_argument('--validation-rows', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--hash-threshold', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    dataset = args.dataset_dir.expanduser().resolve()
    root = args.output_dir.expanduser().resolve()
    if root == dataset or dataset in root.parents:
        parser.error('Choose an output directory outside the original dataset directory.')
    if min(args.fit_rows, args.train_rows, args.validation_rows, args.batch_size) <= 0:
        parser.error('Row counts and batch size must be positive.')
    names = ['preprocessor.json', 'preparation.json', 'train_ssl_features.parquet',
             'train_features.parquet', 'train_targets.parquet',
             'validation_features.parquet', 'validation_targets.parquet',
             'train_eligibility_by_site_application.csv',
             'validation_eligibility_by_site_application.csv']
    if any((root / name).exists() for name in names):
        parser.error('Output files already exist. Choose a new output directory.')
    root.mkdir(parents=True, exist_ok=True)
    options = {'hash_threshold': args.hash_threshold, 'seed': args.seed}
    print('Fitting preprocessing on a bounded training-input sample...', flush=True)
    fit_records = []
    for records, _ in iter_batches(dataset, 'train', args.batch_size, supervised=False,
                                    max_rows=args.fit_rows, **options):
        fit_records.extend(records)
    prep = FlowPreprocessor().fit(fit_records)
    prep.save(root / 'preprocessor.json')
    print('Writing SSL and supervised batches...', flush=True)
    counts = {}
    audits = {}
    for split, name, supervised, limit in [('train', 'train_ssl', False, args.train_rows),
                                            ('train', 'train', True, args.train_rows),
                                            ('validation', 'validation', True, args.validation_rows)]:
        counts[name], audit = write_split(root, dataset, prep, split, name, supervised=supervised,
                                          max_rows=limit, batch_size=args.batch_size, **options)
        if audit is not None:
            audits[name] = audit
        print(f'{name}: {counts[name]} rows', flush=True)
    summary = {
        'counts': counts, 'fit_rows': len(fit_records), 'seed': args.seed,
        'hash_threshold': args.hash_threshold, 'hash_modulus': 1000, 'batch_size': args.batch_size,
        'sampling': 'Hash filter followed by a scan-order candidate limit before label eligibility; not representative.',
        'supervised_filter': 'First matching reason: zero end RTT; invalid end RTT; invalid delta RTT; invalid end time; end after cutoff; otherwise kept. End time is an arrival proxy.',
        'candidate_eligibility': audits,
        'ssl_filter': 'start-time split only, no end-event fields or targets.',
        'numeric_features': list(NUMERIC_FEATURES), 'categorical_features': list(CATEGORICAL_FEATURES),
        'duckdb': duckdb.__version__, 'pyarrow': pa.__version__, 'numpy': np.__version__,
        'warning': 'Exploratory sample. Test data is not prepared. Category values may be sensitive.',
    }
    (root / 'preparation.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
