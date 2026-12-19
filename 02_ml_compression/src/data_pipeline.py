#Zero-leakage data loading, chronological splitting, and regularized scaling.

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

FEATURE_COLS: Tuple[str, ...] = (
    "temp_mcu_raw",
    "light1_raw",
    "light2_raw",
    "light3_raw",
    "light4_raw",
    "pot_raw",
)
LABEL_COL: str = "btn_anomaly"
REQUIRED_COLS: Tuple[str, ...] = ("host_ts", "timestamp_ms") + FEATURE_COLS + (LABEL_COL,)
ADC_MIN: int = 0
ADC_MAX: int = 1023


def load_session_csv(path: Union[str, Path]) -> List[Dict[str, object]]:
    """Load and validate a Phase 1 telemetry CSV session.

    Validates schema, integer ADC bounds [0, 1023], binary labels {0, 1}, and
    monotonic non-decreasing Arduino timestamp_ms.
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Session CSV not found: {csv_path}")

    rows: List[Dict[str, object]] = []
    prev_ts: Optional[int] = None

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {csv_path}")

        missing = [col for col in REQUIRED_COLS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns in {csv_path.name}: {missing}")

        for line_num, raw in enumerate(reader, start=2):
            ts_ms = int(raw["timestamp_ms"])
            if ts_ms < 0:
                raise ValueError(f"{csv_path.name}:{line_num} negative timestamp_ms={ts_ms}")
            if prev_ts is not None and ts_ms < prev_ts:
                raise ValueError(
                    f"{csv_path.name}:{line_num} non-monotonic timestamp_ms: "
                    f"{ts_ms} < {prev_ts}"
                )
            prev_ts = ts_ms

            parsed: Dict[str, object] = {
                "host_ts": raw["host_ts"],
                "timestamp_ms": ts_ms,
            }
            for col in FEATURE_COLS:
                val = int(raw[col])
                if not (ADC_MIN <= val <= ADC_MAX):
                    raise ValueError(
                        f"{csv_path.name}:{line_num} {col}={val} outside [{ADC_MIN}, {ADC_MAX}]"
                    )
                parsed[col] = val

            label = int(raw[LABEL_COL])
            if label not in (0, 1):
                raise ValueError(f"{csv_path.name}:{line_num} invalid {LABEL_COL}={label}")
            parsed[LABEL_COL] = label
            rows.append(parsed)

    if not rows:
        raise ValueError(f"No data rows found in {csv_path}")

    return rows


def extract_feature_matrix(
    rows: Sequence[Dict[str, object]],
    feature_cols: Sequence[str] = FEATURE_COLS,
) -> List[List[float]]:
    """Extract numeric feature vectors [N x C] in canonical column order."""
    return [[float(row[col]) for col in feature_cols] for row in rows]


def extract_labels(rows: Sequence[Dict[str, object]]) -> List[int]:
    """Extract binary ground-truth labels [N] (0=normal, 1=anomaly)."""
    return [int(row[LABEL_COL]) for row in rows]


def extract_anomaly_episodes(labels: Sequence[int]) -> List[Tuple[int, int]]:
    """Return inclusive (start_idx, end_idx) spans for contiguous runs of 1s."""
    episodes: List[Tuple[int, int]] = []
    start: Optional[int] = None

    for idx, val in enumerate(labels):
        if int(val) == 1 and start is None:
            start = idx
        elif int(val) == 0 and start is not None:
            episodes.append((start, idx - 1))
            start = None

    if start is not None:
        episodes.append((start, len(labels) - 1))

    return episodes


def chronological_normal_split(
    session_rows: Sequence[Dict[str, object]],
    train_ratio: float = 0.80,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Filter strictly normal rows (btn_anomaly == 0) and split chronologically.

    Preserves temporal order (no random shuffling) to avoid temporal data leakage:
    the model trains on earlier normal readings and validates on later normal readings.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    normal_rows = [row for row in session_rows if int(row[LABEL_COL]) == 0]
    if len(normal_rows) < 2:
        raise ValueError(f"Need at least 2 normal rows to split, got {len(normal_rows)}")

    split_idx = int(round(len(normal_rows) * train_ratio))
    split_idx = max(1, min(len(normal_rows) - 1, split_idx))

    train_rows = normal_rows[:split_idx]
    val_rows = normal_rows[split_idx:]
    return train_rows, val_rows


class RegularizedStandardScaler:
    """Z-score scaler with a physical ADC minimum standard deviation floor.

    Formula per channel c:
        sigma_eff[c] = max(sigma_train[c], sigma_floor)
        z[c] = (x[c] - mean[c]) / sigma_eff[c]

    Why this exists:
        On quasi-constant channels during morning training (e.g., pot_raw with
        sigma=0.48 ADC counts or temp_mcu_raw with sigma=0.77), standard z-score
        divides by near-zero noise, amplifying a 1-2 bit ADC fluctuation into >3 sigma
        and causing INT8 saturation under domain shift. A physical floor (e.g., 10.0
        ADC counts ~= 1% of the 10-bit ADC range) prevents noise explosion while
        preserving sensitivity to true anomalies and strong domain shifts.
    """

    def __init__(
        self,
        sigma_floor: float = 10.0,
        feature_cols: Sequence[str] = FEATURE_COLS,
    ) -> None:
        if sigma_floor <= 0.0:
            raise ValueError(f"sigma_floor must be > 0, got {sigma_floor}")
        self.sigma_floor: float = float(sigma_floor)
        self.feature_cols: Tuple[str, ...] = tuple(feature_cols)
        self.means_: List[float] = []
        self.raw_stds_: List[float] = []
        self.effective_stds_: List[float] = []
        self.floored_mask_: List[bool] = []
        self.n_samples_seen_: int = 0

    @property
    def is_fitted(self) -> bool:
        return len(self.means_) > 0

    def fit(
        self,
        X_normal: Sequence[Sequence[float]],
        labels: Optional[Sequence[int]] = None,
    ) -> "RegularizedStandardScaler":
        """Fit channel means and regularized stds strictly on normal data."""
        if not X_normal:
            raise ValueError("Cannot fit RegularizedStandardScaler on empty data")

        if labels is not None:
            if len(labels) != len(X_normal):
                raise ValueError("labels length must match X_normal length")
            if any(int(y) != 0 for y in labels):
                raise ValueError(
                    "Data leakage guard triggered: scaler.fit() received anomaly rows (label != 0)"
                )

        n_samples = len(X_normal)
        n_features = len(X_normal[0])
        if n_features != len(self.feature_cols):
            raise ValueError(
                f"Expected {len(self.feature_cols)} features, got {n_features}"
            )

        means: List[float] = []
        raw_stds: List[float] = []
        eff_stds: List[float] = []
        floored: List[bool] = []

        for c in range(n_features):
            col_vals = [float(row[c]) for row in X_normal]
            mu = sum(col_vals) / n_samples
            var = sum((v - mu) ** 2 for v in col_vals) / n_samples
            sd = math.sqrt(var)
            sd_eff = max(sd, self.sigma_floor)

            means.append(mu)
            raw_stds.append(sd)
            eff_stds.append(sd_eff)
            floored.append(sd < self.sigma_floor)

        self.means_ = means
        self.raw_stds_ = raw_stds
        self.effective_stds_ = eff_stds
        self.floored_mask_ = floored
        self.n_samples_seen_ = n_samples
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> List[List[float]]:
        """Transform feature matrix [N x C] using fitted means and effective stds."""
        if not self.is_fitted:
            raise RuntimeError("RegularizedStandardScaler must be fitted before transform()")

        n_features = len(self.means_)
        transformed: List[List[float]] = []
        for row in X:
            if len(row) != n_features:
                raise ValueError(f"Expected {n_features} features, got {len(row)}")
            transformed.append(
                [
                    (float(row[c]) - self.means_[c]) / self.effective_stds_[c]
                    for c in range(n_features)
                ]
            )
        return transformed

    def inverse_transform(self, Z: Sequence[Sequence[float]]) -> List[List[float]]:
        """Recover raw ADC-scale values from normalized vectors."""
        if not self.is_fitted:
            raise RuntimeError(
                "RegularizedStandardScaler must be fitted before inverse_transform()"
            )

        n_features = len(self.means_)
        return [
            [float(row[c]) * self.effective_stds_[c] + self.means_[c] for c in range(n_features)]
            for row in Z
        ]

    def to_dict(self) -> Dict[str, object]:
        """Serialize fitted parameters cleanly to a JSON-compatible dictionary."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted RegularizedStandardScaler")
        return {
            "feature_cols": list(self.feature_cols),
            "sigma_floor": self.sigma_floor,
            "n_samples_seen": self.n_samples_seen_,
            "means": list(self.means_),
            "raw_stds": list(self.raw_stds_),
            "effective_stds": list(self.effective_stds_),
            "floored_mask": list(self.floored_mask_),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "RegularizedStandardScaler":
        """Restore a fitted scaler from its serialized dictionary."""
        scaler = cls(
            sigma_floor=float(payload["sigma_floor"]),
            feature_cols=tuple(payload["feature_cols"]),
        )
        scaler.n_samples_seen_ = int(payload["n_samples_seen"])
        scaler.means_ = [float(v) for v in payload["means"]]
        scaler.raw_stds_ = [float(v) for v in payload["raw_stds"]]
        scaler.effective_stds_ = [float(v) for v in payload["effective_stds"]]
        scaler.floored_mask_ = [bool(v) for v in payload["floored_mask"]]
        return scaler
