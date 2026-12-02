from collections import Counter

import numpy as np
import pandas as pd


def quoted(value):
    return "'" + str(value).replace("'", "''") + "'"


class SampleSampler:
    def __init__(self, connection, path, splits):
        self.connection = connection
        self.path = path
        self.splits = splits

    def sample(self, partition, count, seed):
        train_end = quoted(self.splits['train_end_inclusive'])
        val_end = quoted(self.splits['validation_end_inclusive'])
        if partition == 'train':
            condition = f't <= TIMESTAMPTZ {train_end} AND e <= TIMESTAMPTZ {train_end}'
        else:
            condition = (
                f't > TIMESTAMPTZ {train_end} AND t <= TIMESTAMPTZ {val_end} '
                f'AND e <= TIMESTAMPTZ {val_end}'
            )
        query = f"""
            WITH f AS (
                SELECT *, TRY_CAST(flow_start AS TIMESTAMPTZ) AS t,
                       TRY_CAST(flow_end AS TIMESTAMPTZ) AS e
                FROM read_parquet({quoted(self.path)})
            )
            SELECT start_rtt, date_part('hour', t) AS hour_utc,
                   date_part('dow', t) AS dow_utc,
                   "meta.application" AS application,
                   "meta.experiment_name" AS experiment,
                   "meta.activity_id" AS activity,
                   "meta.ip_version" AS ip_version,
                   delta_rtt
            FROM f
            WHERE {condition} AND end_rtt <> 0
                  AND isfinite(start_rtt) AND isfinite(delta_rtt)
            ORDER BY hash(flow_id, flow_start, {int(seed)}), flow_start, flow_id
            LIMIT {int(count)}
        """
        return self.connection.execute(query).fetchdf()


class SampleFeatures:
    def __init__(self, train):
        numbers = self.numeric(train)
        self.median = np.median(numbers, axis=0)
        self.scale = np.quantile(numbers, .75, axis=0) - np.quantile(numbers, .25, axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        self.vocabularies = {}
        for column in ['application', 'experiment', 'activity', 'ip_version']:
            counts = Counter()
            for value in train[column]:
                category = self.key(value)
                if category is not None:
                    counts[category] += 1
            top = sorted(counts, key=lambda value: (-counts[value], value))[:32]
            vocabulary = {}
            for index, value in enumerate(top, start=2):
                vocabulary[value] = index
            self.vocabularies[column] = vocabulary

    def key(self, value):
        if pd.isna(value):
            return None
        return str(value)

    def numeric(self, frame):
        rtt = frame['start_rtt'].to_numpy(dtype=float)
        hour = frame['hour_utc'].to_numpy(dtype=float)
        day = frame['dow_utc'].to_numpy(dtype=float)
        return np.column_stack((np.sign(rtt) * np.log1p(np.abs(rtt)),
                                np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                                np.sin(2 * np.pi * day / 7), np.cos(2 * np.pi * day / 7)))

    def transform(self, frame):
        numbers = (self.numeric(frame) - self.median) / self.scale
        parts = [numbers]
        for column, vocabulary in self.vocabularies.items():
            ids = []
            for value in frame[column]:
                category = self.key(value)
                if category is None:
                    ids.append(0)
                else:
                    ids.append(vocabulary.get(category, 1))
            one_hot = np.eye(len(vocabulary) + 2, dtype=np.float32)[ids]
            parts.append(one_hot)
        return np.column_stack(parts).astype('float32')
