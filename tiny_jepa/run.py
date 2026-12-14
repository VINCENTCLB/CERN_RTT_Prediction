"""Train a small JEPA-style prototype on preprocessed samples, then a frozen probe."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn

from processing.prepared_files import check_labeled_pair, check_split
from tiny_jepa.model import TinyJEPA
from tiny_jepa.preprocessor import FlowPreprocessor, NUMERIC_FEATURES


FEATURE_FILES = ('train_ssl_features.parquet', 'train_features.parquet', 'validation_features.parquet')
TARGET_FILES = ('train_targets.parquet', 'validation_targets.parquet')


def feature_batch(batch, num_features, cardinalities):
    if set(batch.schema.names) != {'row_id', 'x_num', 'x_cat'}:
        raise ValueError('Feature file must contain only row_id, x_num and x_cat')
    num_type = batch.schema.field('x_num').type
    cat_type = batch.schema.field('x_cat').type
    if (batch.schema.field('row_id').type != pa.int64()
            or not pa.types.is_fixed_size_list(num_type) or num_type.list_size != num_features
            or num_type.value_type != pa.float32()
            or not pa.types.is_fixed_size_list(cat_type) or cat_type.list_size != len(cardinalities)
            or cat_type.value_type != pa.int64()):
        raise ValueError('Feature file types do not match the preprocessing schema')
    row_ids = batch.column('row_id')
    if row_ids.null_count:
        raise ValueError('Missing row_id')

    def matrix(name):
        column = batch.column(name)
        values = column.flatten()
        if column.null_count or values.null_count:
            raise ValueError('Feature arrays must contain only numeric values')
        return values.to_numpy(zero_copy_only=False, writable=True).reshape(
            batch.num_rows, column.type.list_size
        )

    numbers, categories = matrix('x_num'), matrix('x_cat')
    if not np.isfinite(numbers).all():
        raise ValueError('Non-finite numerical feature')
    for i, cardinality in enumerate(cardinalities):
        if np.any(categories[:, i] < 0) or np.any(categories[:, i] >= cardinality):
            raise ValueError('Categorical ID is outside the training vocabulary')
    return row_ids.to_numpy(), torch.from_numpy(numbers), torch.from_numpy(categories)


def read_features(path, batch_size, num_features, cardinalities):
    if batch_size <= 0:
        raise ValueError("Expected a positive batch size")
    split = Path(path).name.removesuffix('_features.parquet')
    with pq.ParquetFile(path) as features:
        check_split(split, features.metadata)
        # Amortize decoding and validation without changing optimizer batch boundaries.
        block_size = batch_size * max(1, 65536 // batch_size)
        for batch in features.iter_batches(batch_size=block_size):
            ids, numbers, categories = feature_batch(batch, num_features, cardinalities)
            for start in range(0, batch.num_rows, batch_size):
                rows = slice(start, start + batch_size)
                yield ids[rows], numbers[rows], categories[rows]


def read_labeled(feature_path, target_path, batch_size, num_features, cardinalities):
    split = Path(feature_path).name.removesuffix('_features.parquet')
    with pq.ParquetFile(feature_path) as features, pq.ParquetFile(target_path) as targets:
        check_labeled_pair(split, features.metadata, targets.metadata)
        feature_batches = features.iter_batches(batch_size=batch_size)
        target_batches = targets.iter_batches(batch_size=batch_size)
        for feature, target in zip_longest(feature_batches, target_batches):
            if feature is None or target is None:
                raise ValueError('Feature and target batches differ in length')
            if set(target.schema.names) != {'row_id', 'y'}:
                raise ValueError('Target file must contain only row_id and y')
            if target.schema.field('row_id').type != pa.int64() or target.schema.field('y').type != pa.float64():
                raise ValueError('Target row_id must be int64 and y must be float64')
            row_ids, x_num, x_cat = feature_batch(feature, num_features, cardinalities)
            label = target.to_pydict()
            if not np.array_equal(row_ids, label['row_id']):
                raise ValueError('Feature and target row_id values do not align')
            try:
                y = np.asarray(label['y'], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError('Target values must be numeric and non-null') from exc
            if not np.isfinite(y).all():
                raise ValueError('Non-finite target values')
            yield row_ids, x_num, x_cat, y


def check_unique(batches):
    seen = set()
    for batch in batches:
        row_ids = batch[0]
        if len(set(row_ids)) != len(row_ids) or any(row_id in seen for row_id in row_ids):
            raise ValueError('Duplicate row_id in processed data')
        seen.update(row_ids)
    if not seen:
        raise ValueError('Processed sample is empty')
    return len(seen)


def frozen_embedding(model, x_num, x_cat):
    with torch.no_grad():
        tokens = model.context_tokenizer(x_num, x_cat)
        return model.context_encoder(tokens).mean(dim=1)


def score(y, prediction):
    errors = np.asarray(prediction, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return {'mae': float(np.abs(errors).mean()), 'rmse': float(np.sqrt(np.mean(errors ** 2)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--head-epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-model', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.head_epochs < 1 or args.batch_size < 2:
        parser.error('epochs and head-epochs must be positive; batch-size must be at least 2')
    root = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if root == output:
        parser.error('output-dir must be different from data-dir')
    if (output / 'results.json').exists() or (output / 'tiny_jepa.pt').exists():
        parser.error('Output files already exist. Choose a new output directory.')
    for name in (*FEATURE_FILES, *TARGET_FILES, 'preprocessor.json'):
        if not (root / name).is_file():
            parser.error(f'Missing processed file: {root / name}')
    if any(pq.ParquetFile(root / name).metadata.num_rows > 200_000 for name in (*FEATURE_FILES, *TARGET_FILES)):
        parser.error('This prototype accepts at most 200,000 rows per file; use a bounded sample.')
    prep = FlowPreprocessor.load(root / 'preprocessor.json')
    cardinalities = prep.category_cardinalities
    n_num = len(NUMERIC_FEATURES)
    ssl_path = root / FEATURE_FILES[0]
    train_path, val_path = root / FEATURE_FILES[1], root / FEATURE_FILES[2]
    train_y, val_y = root / TARGET_FILES[0], root / TARGET_FILES[1]
    counts = {
        'train_ssl': check_unique(read_features(ssl_path, args.batch_size, n_num, cardinalities)),
        'train_labeled': check_unique(read_labeled(train_path, train_y, args.batch_size, n_num, cardinalities)),
        'validation_labeled': check_unique(read_labeled(val_path, val_y, args.batch_size, n_num, cardinalities)),
    }

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = TinyJEPA(n_num, cardinalities, embed_dim=32, heads=4, depth=1)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=0.001)
    history = []
    for epoch in range(args.epochs):
        model.train()
        loss_sum = std_sum = seen = 0
        for _, x_num, x_cat in read_features(ssl_path, args.batch_size, n_num, cardinalities):
            optimizer.zero_grad()
            result = model(x_num, x_cat, mask_ratio=0.3)
            if not torch.isfinite(result['loss']):
                raise ValueError('Non-finite JEPA loss')
            result['loss'].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.update_target(momentum=0.99)
            n = len(x_num)
            loss_sum += float(result['loss'].detach()) * n
            std_sum += float(result['embedding_std']) * n
            seen += n
        history.append({'epoch': epoch + 1, 'loss': loss_sum / seen, 'embedding_std': std_sum / seen})
        print(f"SSL epoch {epoch + 1}/{args.epochs}: loss={loss_sum / seen:.4f}", flush=True)

    # Target scaling and baseline use only the labeled training sample.
    y_train = np.concatenate([batch[3] for batch in read_labeled(train_path, train_y, args.batch_size, n_num, cardinalities)])
    y_center = float(np.median(y_train))
    y_scale = float(np.quantile(y_train, 0.75) - np.quantile(y_train, 0.25))
    if y_scale < 1e-8:
        y_scale = 1.0
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = nn.Linear(32, 1)
    head_optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    for epoch in range(args.head_epochs):
        for _, x_num, x_cat, y in read_labeled(train_path, train_y, args.batch_size, n_num, cardinalities):
            embedding = frozen_embedding(model, x_num, x_cat)
            target = torch.from_numpy(((y - y_center) / y_scale).astype(np.float32)).reshape(-1, 1)
            head_optimizer.zero_grad()
            loss = nn.functional.smooth_l1_loss(head(embedding), target)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite regression loss')
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            head_optimizer.step()
    head.eval()
    predictions, actual = [], []
    with torch.no_grad():
        for _, x_num, x_cat, y in read_labeled(val_path, val_y, args.batch_size, n_num, cardinalities):
            predictions.append(head(frozen_embedding(model, x_num, x_cat)).flatten().numpy() * y_scale + y_center)
            actual.append(y)
    y_val = np.concatenate(actual)
    predicted = np.concatenate(predictions)
    if not np.isfinite(predicted).all():
        raise ValueError('Non-finite validation predictions')
    results = {
        'model': 'small JEPA-style prototype with frozen-encoder regression head; not exact T-JEPA',
        'seed': args.seed, 'rows': counts,
        'hyperparameters': {'embedding_dim': 32, 'heads': 4, 'depth': 1, 'mask_ratio': 0.3,
                            'batch_size': args.batch_size, 'ema_momentum': 0.99,
                            'ssl_epochs': args.epochs, 'head_epochs': args.head_epochs},
        'ssl_training': history,
        'validation': {'zero_change': score(y_val, np.zeros_like(y_val)),
                       'train_median': score(y_val, np.full_like(y_val, y_center)),
                       'frozen_jepa_probe': score(y_val, predicted)},
        'limitations': ['Small sample and a single seed; not a performance conclusion.',
                        'Physical RTT units are not verified.',
                        'Embedding std is the mean of within-batch, per-field sample variation.',
                        'No anti-collapse regularization; monitor representation collapse.',
                        'No test partition is loaded.'],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    if args.save_model:
        torch.save({'model': model.state_dict(), 'head': head.state_dict(),
                    'categorical_cardinalities': cardinalities, 'numeric_features': n_num,
                    'y_center': y_center, 'y_scale': y_scale}, output / 'tiny_jepa.pt')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
