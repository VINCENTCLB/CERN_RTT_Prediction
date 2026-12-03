"""Read Firefly start-time features in bounded batches."""

import json
from pathlib import Path

import duckdb
import numpy as np


INPUT_FIELDS = (
    'flow_start', 'start_rtt', 'meta.application', 'meta.experiment_name',
    'meta.activity_id', 'meta.ip_version',
)


def iter_batches(dataset_dir, split, batch_size=1024, *, supervised=True,
                 require_end_by_cutoff=True, max_rows=None,
                 hash_threshold=None, hash_modulus=1000, seed=42):
    """Yield ``(records, targets)`` without loading a partition into pandas.

    ``records`` is a list of dictionaries containing only ``INPUT_FIELDS``.
    ``targets`` is a float64 array of delta RTTs or ``None`` for SSL. The
    start-time split is parsed in UTC. For supervised data, exact-zero end RTT
    is excluded; by default the flow must end by the split cutoff as a proxy
    for label availability. Both conditions are offline label-eligibility
    checks, never input features. End time cannot prove telemetry arrival.

    SSL never reads end-event columns or labels. ``max_rows`` is for debugging:
    it takes the first eligible scan rows and is not a representative sample.
    A deterministic hash filter can be enabled with ``hash_threshold``, using
    ``hash(flow_id, flow_start, seed) % hash_modulus < hash_threshold``. Its
    approximate fraction is threshold/modulus; pin DuckDB for repeatability.
    Combining it with ``max_rows`` can bias the resulting capped sample.
    The generator owns its connection; exhaust it or call ``close()``. It is
    designed for a single reader, not multiple unsharded DataLoader workers.
    DuckDB and PyArrow are required for the streaming Arrow reader.
    """
    if split not in ('train', 'validation'):
        raise ValueError("split must be 'train' or 'validation'")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    if max_rows is not None and (isinstance(max_rows, bool) or
                                 not isinstance(max_rows, int) or max_rows <= 0):
        raise ValueError('max_rows must be a positive integer or None')
    if not isinstance(supervised, bool) or not isinstance(require_end_by_cutoff, bool):
        raise ValueError('supervised and require_end_by_cutoff must be booleans')
    if isinstance(hash_modulus, bool) or not isinstance(hash_modulus, int) or not 0 < hash_modulus < 2**63:
        raise ValueError('hash_modulus must be a positive integer below 2^63')
    if hash_threshold is not None and (isinstance(hash_threshold, bool) or
                                       not isinstance(hash_threshold, int) or
                                       not 0 < hash_threshold <= hash_modulus):
        raise ValueError('hash_threshold must be an integer in [1, hash_modulus] or None')
    if isinstance(seed, bool) or not isinstance(seed, int) or not -(2**63) <= seed < 2**63:
        raise ValueError('seed must be a signed 64-bit integer')

    root = Path(dataset_dir).expanduser()
    config = json.loads((root / 'splits.json').read_text(encoding='utf-8'))
    train_end = config['train_end_inclusive']
    val_end = config['validation_end_inclusive']
    source = root / 'flows.parquet'
    fields = ', '.join('"' + field.replace('"', '""') + '"' for field in INPUT_FIELDS)
    select = fields + (', delta_rtt' if supervised else '')
    start = 'TRY_CAST(flow_start AS TIMESTAMPTZ)'
    if split == 'train':
        predicate = f'{start} <= CAST(? AS TIMESTAMPTZ)'
        arguments = [str(source), train_end]
        cutoff = train_end
    else:
        predicate = f'{start} > CAST(? AS TIMESTAMPTZ) AND {start} <= CAST(? AS TIMESTAMPTZ)'
        arguments = [str(source), train_end, val_end]
        cutoff = val_end
    if supervised:
        predicate += ' AND end_rtt <> 0 AND isfinite(end_rtt) AND isfinite(delta_rtt)'
        if require_end_by_cutoff:
            predicate += ' AND TRY_CAST(flow_end AS TIMESTAMPTZ) <= CAST(? AS TIMESTAMPTZ)'
            arguments.append(cutoff)
    if hash_threshold is not None:
        predicate += ' AND hash(flow_id, flow_start, CAST(? AS BIGINT)) % CAST(? AS UBIGINT) < CAST(? AS UBIGINT)'
        arguments.extend([seed, hash_modulus, hash_threshold])
    limit = f' LIMIT {max_rows}' if max_rows is not None else ''
    query = f'SELECT {select} FROM read_parquet(?) WHERE {predicate}{limit}'

    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone = 'UTC'")
        relation = connection.sql(query, params=arguments)
        with relation.to_arrow_reader(batch_size=batch_size) as reader:
            for batch in reader:
                columns = batch.to_pydict()
                targets = np.asarray(columns.pop('delta_rtt'), dtype=np.float64) if supervised else None
                records = [{name: columns[name][index] for name in INPUT_FIELDS}
                           for index in range(batch.num_rows)]
                yield records, targets
    finally:
        connection.close()


def iter_labeled_candidates(dataset_dir, split, batch_size, *, max_rows,
                            hash_threshold, seed=42, hash_modulus=1000):
    """Select the bounded cohort first, then classify offline label eligibility.

    Site labels and reasons are returned for the aggregate audit only. They are
    never included in records passed to the feature preprocessor.
    """
    if split not in ('train', 'validation'):
        raise ValueError("split must be 'train' or 'validation'")
    if batch_size <= 0 or max_rows <= 0 or not 0 < hash_threshold <= hash_modulus:
        raise ValueError('Invalid candidate batch size, limit, or hash threshold')
    root = Path(dataset_dir).expanduser()
    config = json.loads((root / 'splits.json').read_text(encoding='utf-8'))
    train_end = config['train_end_inclusive']
    val_end = config['validation_end_inclusive']
    start = 'TRY_CAST(flow_start AS TIMESTAMPTZ)'
    if split == 'train':
        predicate = f'{start} <= CAST(? AS TIMESTAMPTZ)'
        args = [str(root / 'flows.parquet'), train_end]
        cutoff = train_end
    else:
        predicate = f'{start} > CAST(? AS TIMESTAMPTZ) AND {start} <= CAST(? AS TIMESTAMPTZ)'
        args = [str(root / 'flows.parquet'), train_end, val_end]
        cutoff = val_end
    predicate += ' AND hash(flow_id, flow_start, CAST(? AS BIGINT)) % CAST(? AS UBIGINT) < CAST(? AS UBIGINT)'
    args.extend([seed, hash_modulus, hash_threshold, cutoff])
    fields = ', '.join('"' + field.replace('"', '""') + '"' for field in INPUT_FIELDS)
    query = f'''
        WITH candidates AS MATERIALIZED (
            SELECT {fields}, flow_end, end_rtt, delta_rtt,
                   "meta.cric.src.name" AS audit_src_site,
                   "meta.cric.dst.name" AS audit_dst_site
            FROM read_parquet(?) WHERE {predicate} LIMIT {int(max_rows)}
        )
        SELECT *, CASE
            WHEN end_rtt = 0 THEN 'zero_end_rtt'
            WHEN end_rtt IS NULL OR NOT isfinite(end_rtt) THEN 'invalid_end_rtt'
            WHEN delta_rtt IS NULL OR NOT isfinite(delta_rtt) THEN 'invalid_delta_rtt'
            WHEN TRY_CAST(flow_end AS TIMESTAMPTZ) IS NULL
              OR TRY_CAST(flow_end AS TIMESTAMPTZ) < TRY_CAST(flow_start AS TIMESTAMPTZ)
                THEN 'invalid_end_time'
            WHEN TRY_CAST(flow_end AS TIMESTAMPTZ) > CAST(? AS TIMESTAMPTZ)
                THEN 'end_after_cutoff'
            ELSE 'kept' END AS eligibility
        FROM candidates
    '''
    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone = 'UTC'")
        with connection.sql(query, params=args).to_arrow_reader(batch_size=batch_size) as reader:
            for batch in reader:
                columns = batch.to_pydict()
                records = [{name: columns[name][index] for name in INPUT_FIELDS}
                           for index in range(batch.num_rows)]
                yield (records, columns['delta_rtt'], columns['eligibility'],
                       columns['audit_src_site'], columns['audit_dst_site'])
    finally:
        connection.close()
