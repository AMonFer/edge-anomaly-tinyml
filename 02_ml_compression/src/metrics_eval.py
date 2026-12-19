#Auditable evaluation metrics, zero-label threshold calibration, and XAI attribution.
import math
from typing import Dict, List, Optional, Sequence, Tuple

from data_pipeline import FEATURE_COLS, extract_anomaly_episodes

SECONDS_PER_DAY: float = 86400.0
MAD_NORMAL_CONSISTENCY: float = 1.4826  # Consistency factor for Gaussian sigma


def compute_auprc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Compute exact stepwise Average Precision.

    Groups tied scores into a single threshold step so quantized INT8 models
    with discrete score ties are evaluated without ordering bias.
    """
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    if not y_true:
        raise ValueError("y_true and scores must not be empty")

    total_positives = sum(1 for y in y_true if int(y) == 1)
    if total_positives == 0:
        raise ValueError("Cannot compute AUPRC when there are no positive samples")

    paired = sorted(
        zip((float(s) for s in scores), (int(y) for y in y_true)),
        key=lambda item: item[0],
        reverse=True,
    )

    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0

    idx = 0
    n = len(paired)
    while idx < n:
        current_score = paired[idx][0]
        # Consume all items tied at current_score together
        while idx < n and paired[idx][0] == current_score:
            if paired[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1

        recall = tp / total_positives
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall

    return ap


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated empirical quantile (matches numpy.quantile default)."""
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])

    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _median(sorted_vals: Sequence[float]) -> float:
    return _linear_quantile(sorted_vals, 0.5)


def calibrate_unsupervised_threshold(
    val_normal_scores: Sequence[float],
    method: str = "quantile",
    q: float = 0.995,
    mad_k: float = 6.0,
) -> float:
    """Calibrate an anomaly decision threshold using ONLY normal validation scores.

    Supported zero-label methods:
      - "quantile": empirical upper quantile (e.g., q=0.995 -> 99.5th percentile).
      - "mad": robust Median + k * (1.4826 * MAD), resistant to mild validation outliers.
    """
    if not val_normal_scores:
        raise ValueError("val_normal_scores must not be empty")

    sorted_scores = sorted(float(s) for s in val_normal_scores)

    if method == "quantile":
        return _linear_quantile(sorted_scores, q)

    if method == "mad":
        if mad_k <= 0.0:
            raise ValueError(f"mad_k must be > 0, got {mad_k}")
        med = _median(sorted_scores)
        abs_devs = sorted(abs(s - med) for s in sorted_scores)
        mad = _median(abs_devs)
        robust_sigma = MAD_NORMAL_CONSISTENCY * mad
        if robust_sigma == 0.0:
            # Degenerate constant-score fallback: use population std
            mean = sum(sorted_scores) / len(sorted_scores)
            robust_sigma = math.sqrt(
                sum((s - mean) ** 2 for s in sorted_scores) / len(sorted_scores)
            )
        return med + mad_k * robust_sigma

    raise ValueError(f"Unknown threshold calibration method: {method!r}")


def evaluate_operational_metrics(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float,
    sample_period_sec: float = 5.0,
) -> Dict[str, object]:
    """Compute sample-level and episode-level operational metrics at a fixed threshold.

    Distinguishes between:
      - false_positive_samples_per_day: individual normal samples above threshold scaled to 24h.
      - false_alert_events_per_day (FPR/day): contiguous false-alarm episodes scaled to 24h
        (clinically aligned with Alert Fatigue).
      - episode_recall: fraction of true anomaly episodes detected (>= 1 alert inside episode).
    """
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    if sample_period_sec <= 0.0:
        raise ValueError(f"sample_period_sec must be > 0, got {sample_period_sec}")

    y_bin = [int(y) for y in y_true]
    preds = [1 if float(s) > float(threshold) else 0 for s in scores]

    tp = sum(1 for y, p in zip(y_bin, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(y_bin, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(y_bin, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(y_bin, preds) if y == 1 and p == 0)

    n_normal = tn + fp
    n_pos = tp + fn
    normal_days = (n_normal * sample_period_sec) / SECONDS_PER_DAY if n_normal > 0 else 0.0

    sample_fpr = fp / n_normal if n_normal > 0 else 0.0
    sample_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sample_recall = tp / n_pos if n_pos > 0 else 0.0
    sample_f1 = (
        2.0 * sample_precision * sample_recall / (sample_precision + sample_recall)
        if (sample_precision + sample_recall) > 0
        else 0.0
    )

    # Contiguous false-alarm events occurring strictly on normal timestamps
    fp_flags = [1 if (y == 0 and p == 1) else 0 for y, p in zip(y_bin, preds)]
    fp_events = extract_anomaly_episodes(fp_flags)
    false_alert_events = len(fp_events)

    fp_samples_per_day = fp / normal_days if normal_days > 0 else 0.0
    false_alert_events_per_day = false_alert_events / normal_days if normal_days > 0 else 0.0

    # Episode-level recall and detection latency
    true_episodes = extract_anomaly_episodes(y_bin)
    detected_episodes = 0
    detection_delays_sec: List[float] = []

    for start, end in true_episodes:
        first_hit: Optional[int] = None
        for idx in range(start, end + 1):
            if preds[idx] == 1:
                first_hit = idx
                break
        if first_hit is not None:
            detected_episodes += 1
            detection_delays_sec.append((first_hit - start) * sample_period_sec)

    episode_recall = (
        detected_episodes / len(true_episodes) if true_episodes else 0.0
    )
    mean_delay_sec = (
        sum(detection_delays_sec) / len(detection_delays_sec)
        if detection_delays_sec
        else None
    )

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sample_fpr": sample_fpr,
        "sample_precision": sample_precision,
        "sample_recall": sample_recall,
        "sample_f1": sample_f1,
        "normal_hours": (n_normal * sample_period_sec) / 3600.0,
        "false_alert_events": false_alert_events,
        "false_alert_events_per_day": false_alert_events_per_day,
        "false_positive_samples_per_day": fp_samples_per_day,
        "total_episodes": len(true_episodes),
        "detected_episodes": detected_episodes,
        "episode_recall": episode_recall,
        "mean_detection_delay_sec": mean_delay_sec,
    }


def channel_error_attribution(
    per_channel_sq_err: Sequence[float],
    channel_names: Sequence[str] = FEATURE_COLS,
) -> Dict[str, float]:
    """Decompose reconstruction error into percentage contribution per sensor channel."""
    if len(per_channel_sq_err) != len(channel_names):
        raise ValueError("per_channel_sq_err and channel_names must have equal length")

    errs = [max(0.0, float(e)) for e in per_channel_sq_err]
    total = sum(errs)
    if total == 0.0:
        return {name: 0.0 for name in channel_names}

    return {name: 100.0 * (err / total) for name, err in zip(channel_names, errs)}


def summarize_episode_attribution(
    per_channel_sq_errors: Sequence[Sequence[float]],
    episodes: Sequence[Tuple[int, int]],
    channel_names: Sequence[str] = FEATURE_COLS,
) -> List[Dict[str, object]]:
    """Summarize average per-channel error attribution for each labeled anomaly episode."""
    summaries: List[Dict[str, object]] = []
    n_channels = len(channel_names)

    for ep_id, (start, end) in enumerate(episodes, start=1):
        span_len = end - start + 1
        mean_errs = [0.0] * n_channels
        for idx in range(start, end + 1):
            row_err = per_channel_sq_errors[idx]
            for c in range(n_channels):
                mean_errs[c] += float(row_err[c]) / span_len

        pct_map = channel_error_attribution(mean_errs, channel_names=channel_names)
        top_channel = max(pct_map.items(), key=lambda item: item[1])[0]
        summaries.append(
            {
                "episode_id": ep_id,
                "start_idx": start,
                "end_idx": end,
                "length_samples": span_len,
                "mean_total_mse": sum(mean_errs) / n_channels,
                "top_channel": top_channel,
                "channel_pct": pct_map,
            }
        )

    return summaries
