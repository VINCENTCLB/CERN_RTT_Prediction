"""Fit and apply MLP feature scales and category IDs."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

INTEGER_CATEGORY_COLUMNS = (
    "meta.activity_id",
    "meta.ip_version",
)


def parse_flow_starts(values):
    """Parse ISO flow timestamps in UTC, including optional fractional seconds."""
    starts = pd.to_datetime(values, format="ISO8601", utc=True, errors="raise")
    if starts.isna().any():
        raise ValueError("Missing flow_start in prepared sample")
    return starts


class FullPreprocessor:
    def __init__(self):
        """Set the feature order and create empty preprocessing state."""
        self.numeric_columns = [
            "signed_log_start_rtt",
            "utc_hour_sin",
            "utc_hour_cos",
            "utc_weekday_sin",
            "utc_weekday_cos",
            "src_port_log",
            "dst_port_log",
            "start_rtt_missing",
        ]
        self.category_columns = [
            "src_prefix",
            "dst_prefix",
            "meta.application",
            "meta.experiment_name",
            "meta.activity_id",
            "meta.ip_version",
            "meta.syslog.hostname",
        ]
        self.medians = []
        self.scales = []
        self.vocabularies = {}

    @staticmethod
    def _format_id_value(value) -> str | None:
        """Canonical string representation for integer/network IDs (e.g. 123 or 123.0 -> '123')."""
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        if isinstance(value, bool):
            return str(int(value))
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return None
            if float(value).is_integer():
                return str(int(value))
            return str(value)

        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "none", "<na>"}:
            return None
        try:
            as_float = float(text)
            if np.isfinite(as_float) and as_float.is_integer():
                return str(int(as_float))
        except ValueError:
            pass
        return text

    @classmethod
    def _normalize_category_key(cls, column: str, value) -> str | None:
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        if column in INTEGER_CATEGORY_COLUMNS:
            return cls._format_id_value(value)
        text = str(value)
        return None if text == "<NA>" else text

    @classmethod
    def _normalize_category_series(cls, column: str, series: pd.Series) -> pd.Series:
        formatted = [cls._normalize_category_key(column, v) for v in series.tolist()]
        return pd.Series(formatted, index=series.index, dtype="string")

    def fit(self, path):
        """Fit number scales, category IDs, and target scale on training rows."""
        expressions = [
            "sign(start_rtt) * ln(1 + abs(start_rtt))",
            "sin(2 * pi() * hour_utc / 24)",
            "cos(2 * pi() * hour_utc / 24)",
            "sin(2 * pi() * day_of_week_utc / 7)",
            "cos(2 * pi() * day_of_week_utc / 7)",
            'ln(1 + "meta.src_port")',
            'ln(1 + "meta.dst_port")',
        ]
        source = f"read_parquet('{Path(path).as_posix()}')"
        aggregates = []
        for expression in expressions:
            aggregates.append(f"approx_quantile({expression}, [0.25, 0.5, 0.75])")
        aggregates.append("approx_quantile(delta_rtt, [0.25, 0.5, 0.75])")
        connection = duckdb.connect()
        row = connection.execute(
            f"SELECT {', '.join(aggregates)} FROM {source} WHERE split = 'train'"
        ).fetchone()
        for quartiles in row[:-1]:
            median = float(quartiles[1])
            scale = float(quartiles[2] - quartiles[0])
            self.medians.append(median)
            self.scales.append(scale if scale >= 1e-8 else 1.0)
        self.medians.append(0.0)
        self.scales.append(1.0)
        target_quartiles = row[-1]
        self.target_center = float(target_quartiles[1])
        target_scale = float(target_quartiles[2] - target_quartiles[0])
        self.target_scale = target_scale if target_scale >= 1e-8 else 1.0

        for column in self.category_columns:
            name = f'"{column}"'
            rows = connection.execute(
                f"SELECT DISTINCT {name} FROM {source} "
                f"WHERE split = 'train' AND {name} IS NOT NULL ORDER BY {name}"
            ).fetchall()
            keys = sorted(
                {
                    k
                    for item in rows
                    if (k := self._normalize_category_key(column, item[0])) is not None
                }
            )
            self.vocabularies[column] = {
                key: index for index, key in enumerate(keys, start=2)
            }
        connection.close()

    def transform(self, frame):
        """Change flow fields into scaled numbers and category IDs."""
        rtt = frame["start_rtt"].to_numpy(dtype=float)
        hour = frame["hour_utc"].to_numpy(dtype=float)
        weekday = frame["day_of_week_utc"].to_numpy(dtype=float)
        src_port = frame["meta.src_port"].to_numpy(dtype=float)
        dst_port = frame["meta.dst_port"].to_numpy(dtype=float)
        missing_rtt = ~np.isfinite(rtt)
        numbers = np.column_stack(
            (
                np.sign(rtt) * np.log1p(np.abs(rtt)),
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                np.sin(2 * np.pi * weekday / 7),
                np.cos(2 * np.pi * weekday / 7),
                np.log1p(src_port),
                np.log1p(dst_port),
                missing_rtt.astype(float),
            )
        )
        for index in range(len(self.numeric_columns)):
            values = numbers[:, index]
            values[~np.isfinite(values)] = self.medians[index]
            numbers[:, index] = (values - self.medians[index]) / self.scales[index]

        categories = np.empty((len(frame), len(self.category_columns)), dtype=np.int64)
        for index, column in enumerate(self.category_columns):
            normalized = self._normalize_category_series(column, frame[column])
            is_missing = normalized.isna().to_numpy()
            mapped = (
                normalized.map(self.vocabularies[column])
                .fillna(1)
                .to_numpy(dtype=np.int64)
            )
            mapped[is_missing] = 0
            categories[:, index] = mapped
        return numbers.astype(np.float32), categories

    def save(self, path):
        """Save the feature order and fitted preprocessing state to JSON."""
        state = {
            "numeric_columns": self.numeric_columns,
            "category_columns": self.category_columns,
            "medians": self.medians,
            "scales": self.scales,
            "vocabularies": self.vocabularies,
            "target_center": self.target_center,
            "target_scale": self.target_scale,
        }
        Path(path).write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Load the fitted state and check the feature order."""
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        result = cls()
        if (
            state["numeric_columns"] != result.numeric_columns
            or state["category_columns"] != result.category_columns
        ):
            raise ValueError("Preprocessing feature order does not match this code")
        result.medians = state["medians"]
        result.scales = state["scales"]
        result.vocabularies = state["vocabularies"]
        result.target_center = state["target_center"]
        result.target_scale = state["target_scale"]
        return result

    def category_sizes(self):
        """Get each category count with IDs for missing and unseen values."""
        sizes = []
        for column in self.category_columns:
            sizes.append(len(self.vocabularies[column]) + 2)
        return sizes
