"""Train-fitted preprocessing for the first start-time flow feature set."""

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np


NUMERIC_FEATURES = (
    'signed_log_start_rtt', 'utc_hour_sin', 'utc_hour_cos',
    'utc_weekday_sin', 'utc_weekday_cos', 'start_rtt_missing',
)
CATEGORICAL_FEATURES = (
    'meta.application', 'meta.experiment_name', 'meta.activity_id', 'meta.ip_version',
)
MISSING = 0
UNKNOWN = 1


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        return True


def _category(value):
    if _is_missing(value):
        return None
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    return str(value)


def _numeric(row):
    raw = row.get('start_rtt')
    if _is_missing(raw):
        rtt = float('nan')
    else:
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError('start_rtt must be numeric or NULL') from exc
        rtt = math.copysign(math.log1p(abs(value)), value) if math.isfinite(value) else float('nan')

    value = row.get('flow_start')
    try:
        start = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except (ValueError, TypeError) as exc:
        raise ValueError('flow_start must be a valid timezone-aware ISO timestamp') from exc
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError('flow_start must be timezone-aware')
    start = start.astimezone(timezone.utc)
    hour = start.hour
    weekday = (start.weekday() + 1) % 7  # DuckDB day-of-week: Sunday = 0.
    return [rtt, math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * weekday / 7), math.cos(2 * math.pi * weekday / 7)]


class FlowPreprocessor:
    """Fit on a bounded training-only sample; reuse saved state for every split."""

    def __init__(self, max_categories=32):
        if max_categories < 1:
            raise ValueError('max_categories must be positive')
        self.max_categories = int(max_categories)
        self.medians = None
        self.scales = None
        self.vocabularies = None

    def fit(self, records):
        records = list(records)
        if not records:
            raise ValueError('At least one training record is required')
        values = np.asarray([_numeric(row) for row in records], dtype=np.float64)
        medians = []
        scales = []
        for column in values.T:
            present = column[np.isfinite(column)]
            if not len(present):
                medians.append(0.0)
                scales.append(1.0)
                continue
            medians.append(float(np.median(present)))
            q25, q75 = np.quantile(present, [0.25, 0.75])
            scale = float(q75 - q25)
            scales.append(scale if scale >= 1e-8 else 1.0)
        self.medians = medians
        self.scales = scales
        self.vocabularies = {}
        for name in CATEGORICAL_FEATURES:
            counts = Counter(value for row in records if (value := _category(row.get(name))) is not None)
            top = sorted(counts, key=lambda value: (-counts[value], value))[:self.max_categories]
            self.vocabularies[name] = {value: index + 2 for index, value in enumerate(top)}
        return self

    @property
    def category_cardinalities(self):
        self._require_fit()
        return [len(self.vocabularies[name]) + 2 for name in CATEGORICAL_FEATURES]

    def _require_fit(self):
        if self.medians is None or self.scales is None or self.vocabularies is None:
            raise ValueError('Fit or load the preprocessor before transforming data')

    def transform(self, records):
        self._require_fit()
        records = list(records)
        if not records:
            return {'x_num': np.empty((0, len(NUMERIC_FEATURES)), dtype=np.float32),
                    'x_cat': np.empty((0, len(CATEGORICAL_FEATURES)), dtype=np.int64)}
        values = np.asarray([_numeric(row) for row in records], dtype=np.float64)
        missing = ~np.isfinite(values[:, 0])
        values[missing, 0] = self.medians[0]
        values = (values - np.asarray(self.medians)) / np.asarray(self.scales)
        x_num = np.column_stack((values, missing.astype(float))).astype(np.float32)
        x_cat = np.empty((len(records), len(CATEGORICAL_FEATURES)), dtype=np.int64)
        for j, name in enumerate(CATEGORICAL_FEATURES):
            vocabulary = self.vocabularies[name]
            for i, row in enumerate(records):
                value = _category(row.get(name))
                x_cat[i, j] = MISSING if value is None else vocabulary.get(value, UNKNOWN)
        return {'x_num': x_num, 'x_cat': x_cat}

    def save(self, path):
        self._require_fit()
        state = {'version': 1, 'max_categories': self.max_categories,
                 'numeric_features': list(NUMERIC_FEATURES),
                 'categorical_features': list(CATEGORICAL_FEATURES),
                 'medians': self.medians, 'scales': self.scales,
                 'vocabularies': self.vocabularies}
        Path(path).write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding='utf-8'))
        if (state.get('version') != 1 or state.get('numeric_features') != list(NUMERIC_FEATURES)
                or state.get('categorical_features') != list(CATEGORICAL_FEATURES)):
            raise ValueError('Incompatible preprocessing metadata')
        result = cls(state['max_categories'])
        result.medians = state['medians']
        result.scales = state['scales']
        result.vocabularies = state['vocabularies']
        if (len(result.medians) != 5 or len(result.scales) != 5
                or any(not math.isfinite(float(x)) for x in result.medians)
                or any(not math.isfinite(float(x)) or float(x) <= 0 for x in result.scales)
                or set(result.vocabularies) != set(CATEGORICAL_FEATURES)):
            raise ValueError('Invalid preprocessing metadata')
        for vocabulary in result.vocabularies.values():
            if (not isinstance(vocabulary, dict) or len(vocabulary) > result.max_categories
                    or any(not isinstance(k, str) for k in vocabulary)
                    or sorted(vocabulary.values()) != list(range(2, len(vocabulary) + 2))):
                raise ValueError('Invalid category vocabulary')
        return result
