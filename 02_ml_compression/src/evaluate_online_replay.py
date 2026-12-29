"""Offline bit-exact replay of Phase 3 O(1) online calibration (EXP-012).

Compares the static Phase 2 champion (`EXP-010`: AE-Small QAT-INT8 with fixed
S1-Train means and fixed threshold `AE_THRESHOLD_SCORE_Q = 76`) against the
Phase 3 Hybrid O(1) Online Calibrator (`EXP-012`: Welford + gated Q8 EWMA +
persistent drift detector) across:
  1. Individual Phase 1 sessions with cold-start (`S1`, `S3`, `S2`).
  2. Continuous uninterrupted chained stream (`S1-Val -> S3 -> S2`, zero reboots)
     demonstrating live automatic recovery from afternoon jump and S2 `pot=708`.
  3. Compact parameter sensitivity ablation (`ewma_shift` x `thr_floor_q`).

Outputs:
  - `02_ml_compression/reports/metrics/exp012_online_replay_metrics.json`
  - `02_ml_compression/reports/figures/09_online_calibration_before_after.svg`

Usage (from repository root):
    .\\.venv\\Scripts\\python.exe 02_ml_compression/src/evaluate_online_replay.py
"""

import json
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

SRC_DIR = Path(__file__).resolve().parent
ML_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_pipeline as dp  # noqa: E402
import int8_engine as qeng  # noqa: E402
import metrics_eval as me  # noqa: E402
import online_calibration as ocal  # noqa: E402


def _extract_adc_matrix(rows: Sequence[Dict[str, object]]) -> List[List[int]]:
    """Extract raw integer ADC vectors [N x 6] in canonical channel order."""
    return [[int(row[col]) for col in dp.FEATURE_COLS] for row in rows]


def _evaluate_binary_predictions(
    y_true: Sequence[int],
    preds: Sequence[int],
    scores: Sequence[int],
    sample_period_sec: float = 5.0,
) -> Dict[str, object]:
    """Evaluate operational metrics for dynamic-threshold binary predictions."""
    # Map binary predictions {0, 1} to margins {-1.0, +1.0} around threshold 0.0
    # so `metrics_eval.evaluate_operational_metrics` reuses identical accounting.
    margins = [1.0 if int(p) == 1 else -1.0 for p in preds]
    op = me.evaluate_operational_metrics(
        y_true, margins, threshold=0.0, sample_period_sec=sample_period_sec
    )
    has_pos = any(int(y) == 1 for y in y_true)
    auprc = me.compute_auprc(y_true, scores) if has_pos else None
    return {
        "auprc": auprc,
        "tp": op["tp"],
        "fp": op["fp"],
        "tn": op["tn"],
        "fn": op["fn"],
        "sample_fpr": op["sample_fpr"],
        "sample_precision": op["sample_precision"],
        "sample_recall": op["sample_recall"],
        "sample_f1": op["sample_f1"],
        "normal_hours": op["normal_hours"],
        "false_alert_events": op["false_alert_events"],
        "false_alert_events_per_day": op["false_alert_events_per_day"],
        "false_positive_samples_per_day": op["false_positive_samples_per_day"],
        "total_episodes": op["total_episodes"],
        "detected_episodes": op["detected_episodes"],
        "episode_recall": op["episode_recall"],
        "mean_detection_delay_sec": op["mean_detection_delay_sec"],
    }


def run_static_replay(
    q_model: Dict[str, object],
    static_mean_q8: Sequence[int],
    inv_scale_q10: Sequence[int],
    static_thr_q: int,
    rows: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """Replay a session using static Phase 2 S1-Train means and fixed threshold."""
    adcs = _extract_adc_matrix(rows)
    y_true = dp.extract_labels(rows)

    scores: List[int] = []
    preds: List[int] = []
    for adc in adcs:
        x_q_raw = ocal.scale_adc_to_xq_raw_q8(adc, static_mean_q8, inv_scale_q10)
        inf = ocal.int8_forward_from_xq_raw(q_model, x_q_raw)
        score_q = int(inf["score_q"])
        scores.append(score_q)
        preds.append(1 if score_q > static_thr_q else 0)

    metrics = _evaluate_binary_predictions(y_true, preds, scores)
    return {
        "metrics": metrics,
        "scores": scores,
        "preds": preds,
        "thrs": [static_thr_q] * len(rows),
        "drifts": [0] * len(rows),
        "calibrating": [0] * len(rows),
    }


def run_online_replay(
    q_model: Dict[str, object],
    inv_scale_q10: Sequence[int],
    rows: Sequence[Dict[str, object]],
    n_welford: int = ocal.DEFAULT_N_WELFORD,
    warmup_skip: int = ocal.DEFAULT_WARMUP_SKIP,
    ewma_shift: int = ocal.DEFAULT_EWMA_SHIFT,
    k_sigma: int = ocal.DEFAULT_K_SIGMA,
    thr_floor_q: int = ocal.DEFAULT_THR_FLOOR_Q,
    k_drift: int = ocal.DEFAULT_K_DRIFT,
    init_monitoring_mean_q8: Sequence[int] = (),
    init_monitoring_thr_q: int = 0,
) -> Dict[str, object]:
    """Replay a session or chained stream through HybridOnlineCalibratorO1."""
    cal = ocal.HybridOnlineCalibratorO1(
        q_model=q_model,
        inv_scale_q10=inv_scale_q10,
        n_welford=n_welford,
        warmup_skip=warmup_skip,
        ewma_shift=ewma_shift,
        k_sigma=k_sigma,
        thr_floor_q=thr_floor_q,
        k_drift=k_drift,
    )
    if init_monitoring_mean_q8:
        cal.set_monitoring_baseline(init_monitoring_mean_q8, init_monitoring_thr_q)

    adcs = _extract_adc_matrix(rows)
    y_true = dp.extract_labels(rows)

    scores: List[int] = []
    preds: List[int] = []
    thrs: List[int] = []
    drifts: List[int] = []
    calibrating: List[int] = []
    drift_indices: List[int] = []

    for idx, adc in enumerate(adcs):
        out = cal.step(adc)
        scores.append(int(out["score_q"]))
        preds.append(int(out["is_anom"]))
        thrs.append(int(out["thr_q"]))
        drifts.append(int(out["drift"]))
        calibrating.append(int(out["is_calibrating"]))
        if int(out["drift"]) == 1:
            drift_indices.append(idx)

    metrics = _evaluate_binary_predictions(y_true, preds, scores)
    metrics["drift_triggers"] = len(drift_indices)
    metrics["drift_trigger_indices"] = drift_indices
    metrics["calibrating_samples"] = sum(calibrating)
    return {
        "metrics": metrics,
        "scores": scores,
        "preds": preds,
        "thrs": thrs,
        "drifts": drifts,
        "calibrating": calibrating,
    }


def _svg_polyline(
    values: Sequence[float],
    x0: float,
    y0: float,
    width: float,
    height: float,
    y_max: float,
    stride: int = 1,
) -> str:
    """Build an SVG polyline points string mapping series values into a box."""
    n = len(values)
    if n < 2 or y_max <= 0.0:
        return ""
    pts: List[str] = []
    for idx in range(0, n, stride):
        v = max(0.0, min(float(values[idx]), y_max))
        x = x0 + (idx / float(n - 1)) * width
        y = y0 + height - (v / y_max) * height
        pts.append(f"{x:.1f},{y:.1f}")
    if (n - 1) % stride != 0:
        v = max(0.0, min(float(values[-1]), y_max))
        pts.append(f"{x0 + width:.1f},{y0 + height - (v / y_max) * height:.1f}")
    return " ".join(pts)


def generate_comparison_svg(
    static_sessions: Dict[str, Dict[str, object]],
    online_sessions: Dict[str, Dict[str, object]],
    chained_static: Dict[str, object],
    chained_online: Dict[str, object],
    chained_labels: Sequence[int],
    seg_bounds: Tuple[int, int, int],
    output_path: Path,
) -> Path:
    """Generate a self-contained pure-SVG publication comparison figure (zero deps)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1120, 680

    # Colors (clean scientific palette)
    c_bg = "#ffffff"
    c_card = "#f8fafc"
    c_border = "#cbd5e1"
    c_text = "#0f172a"
    c_muted = "#475569"
    c_static = "#dc2626"
    c_online = "#0f766e"
    c_anom = "#fde68a"
    c_drift = "#7c3aed"
    c_thr = "#2563eb"

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{c_bg}"/>',
        '<style>'
        'text { font-family: "Segoe UI", Arial, sans-serif; }'
        '.title { font-size: 18px; font-weight: 700; fill: #0f172a; }'
        '.sub { font-size: 12px; fill: #475569; }'
        '.panel-title { font-size: 13.5px; font-weight: 700; fill: #0f172a; }'
        '.lbl { font-size: 11px; fill: #334155; }'
        '.val { font-size: 11px; font-weight: 700; fill: #0f172a; }'
        '</style>',
        '<text x="28" y="34" class="title">'
        'EXP-012: Static INT8 (EXP-010) vs. Hybrid O(1) Online Calibration (Phase 3 Replay)</text>',
        '<text x="28" y="54" class="sub">'
        'Model: AE-Small QAT-INT8 (500 B PROGMEM, 44 B inference SRAM + 47 B O(1) calibrator) | '
        'Pure integer Q8 Welford + gated EWMA + persistent drift detector</text>',
    ]

    # --- Top Left Panel: Sample FPR (%) Before vs After ---
    lx, ly, lw, lh = 28, 74, 520, 248
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" '
        f'fill="{c_card}" stroke="{c_border}"/>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 24}" class="panel-title">'
        'A. Normal-Sample False Positive Rate (%) — Lower is Better</text>'
    )
    # Legend
    parts.append(f'<rect x="{lx + 290}" y="{ly + 36}" width="12" height="10" fill="{c_static}"/>')
    parts.append(f'<text x="{lx + 306}" y="{ly + 45}" class="lbl">Static (EXP-010)</text>')
    parts.append(f'<rect x="{lx + 402}" y="{ly + 36}" width="12" height="10" fill="{c_online}"/>')
    parts.append(f'<text x="{lx + 418}" y="{ly + 45}" class="lbl">Online O(1)</text>')

    chart_x0, chart_y0, chart_w, chart_h = lx + 54, ly + 62, lw - 80, 146
    for pct in (0, 25, 50, 75, 100):
        yy = chart_y0 + chart_h - (pct / 100.0) * chart_h
        parts.append(
            f'<line x1="{chart_x0}" y1="{yy:.1f}" x2="{chart_x0 + chart_w}" y2="{yy:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{chart_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="lbl">{pct}%</text>'
        )

    sessions_order = [("S1", "S1 Morning"), ("S3", "S3 Afternoon"), ("S2", "S2 Pot=708")]
    group_w = chart_w / 3.0
    for idx, (skey, slabel) in enumerate(sessions_order):
        gx = chart_x0 + idx * group_w + group_w * 0.18
        bw = 40.0
        v_stat = 100.0 * float(static_sessions[skey]["metrics"]["sample_fpr"])
        v_onl = 100.0 * float(online_sessions[skey]["metrics"]["sample_fpr"])

        h_stat = max(2.0, (v_stat / 100.0) * chart_h)
        h_onl = max(2.0, (v_onl / 100.0) * chart_h)
        parts.append(
            f'<rect x="{gx:.1f}" y="{chart_y0 + chart_h - h_stat:.1f}" width="{bw:.1f}" '
            f'height="{h_stat:.1f}" rx="3" fill="{c_static}"/>'
        )
        parts.append(
            f'<text x="{gx + bw / 2:.1f}" y="{chart_y0 + chart_h - h_stat - 5:.1f}" '
            f'text-anchor="middle" class="val">{v_stat:.1f}%</text>'
        )
        parts.append(
            f'<rect x="{gx + bw + 8:.1f}" y="{chart_y0 + chart_h - h_onl:.1f}" width="{bw:.1f}" '
            f'height="{h_onl:.1f}" rx="3" fill="{c_online}"/>'
        )
        parts.append(
            f'<text x="{gx + bw + 8 + bw / 2:.1f}" y="{chart_y0 + chart_h - h_onl - 5:.1f}" '
            f'text-anchor="middle" class="val">{v_onl:.1f}%</text>'
        )
        parts.append(
            f'<text x="{gx + bw + 4:.1f}" y="{chart_y0 + chart_h + 18:.1f}" '
            f'text-anchor="middle" class="lbl">{slabel}</text>'
        )

    # --- Top Right Panel: False Alert Events/Day & Episode Recall ---
    rx, ry, rw, rh = 572, 74, 520, 248
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" '
        f'fill="{c_card}" stroke="{c_border}"/>'
    )
    parts.append(
        f'<text x="{rx + 16}" y="{ry + 24}" class="panel-title">'
        'B. False Alert Events / Day (Alert Fatigue) &amp; Episode Recall</text>'
    )
    r_x0, r_y0, r_w, r_h = rx + 54, ry + 62, rw - 80, 146
    max_fpr_day = 300.0
    for tick in (0, 75, 150, 225, 300):
        yy = r_y0 + r_h - (tick / max_fpr_day) * r_h
        parts.append(
            f'<line x1="{r_x0}" y1="{yy:.1f}" x2="{r_x0 + r_w}" y2="{yy:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{r_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="lbl">{tick}</text>'
        )

    for idx, (skey, slabel) in enumerate(sessions_order):
        gx = r_x0 + idx * (r_w / 3.0) + (r_w / 3.0) * 0.18
        bw = 40.0
        m_st = static_sessions[skey]["metrics"]
        m_on = online_sessions[skey]["metrics"]
        v_stat = float(m_st["false_alert_events_per_day"])
        v_onl = float(m_on["false_alert_events_per_day"])

        h_stat = max(2.0, min(v_stat, max_fpr_day) / max_fpr_day * r_h)
        h_onl = max(2.0, min(v_onl, max_fpr_day) / max_fpr_day * r_h)
        parts.append(
            f'<rect x="{gx:.1f}" y="{r_y0 + r_h - h_stat:.1f}" width="{bw:.1f}" '
            f'height="{h_stat:.1f}" rx="3" fill="{c_static}"/>'
        )
        parts.append(
            f'<text x="{gx + bw / 2:.1f}" y="{r_y0 + r_h - h_stat - 5:.1f}" '
            f'text-anchor="middle" class="val">{v_stat:.1f}</text>'
        )
        parts.append(
            f'<rect x="{gx + bw + 8:.1f}" y="{r_y0 + r_h - h_onl:.1f}" width="{bw:.1f}" '
            f'height="{h_onl:.1f}" rx="3" fill="{c_online}"/>'
        )
        parts.append(
            f'<text x="{gx + bw + 8 + bw / 2:.1f}" y="{r_y0 + r_h - h_onl - 5:.1f}" '
            f'text-anchor="middle" class="val">{v_onl:.1f}</text>'
        )
        ep_txt = f"{slabel} (Ep {m_on['detected_episodes']}/{m_on['total_episodes']})"
        parts.append(
            f'<text x="{gx + bw + 4:.1f}" y="{r_y0 + r_h + 18:.1f}" '
            f'text-anchor="middle" class="lbl">{ep_txt}</text>'
        )

    # --- Bottom Full-Width Panel: Chained Uninterrupted Stream (S1-Val -> S3 -> S2) ---
    bx, by, bw_p, bh_p = 28, 342, 1064, 314
    parts.append(
        f'<rect x="{bx}" y="{by}" width="{bw_p}" height="{bh_p}" rx="8" '
        f'fill="{c_card}" stroke="{c_border}"/>'
    )
    parts.append(
        f'<text x="{bx + 16}" y="{by + 24}" class="panel-title">'
        'C. Continuous Uninterrupted Stream (S1-Val -&gt; S3 Afternoon -&gt; S2 Pot=708, Zero Reboots): '
        'log10(1 + score_q)</text>'
    )
    # Legend row
    parts.append(f'<line x1="{bx + 18}" y1="{by + 42}" x2="{bx + 36}" y2="{by + 42}" stroke="{c_static}" stroke-width="2" opacity="0.65"/>')
    parts.append(f'<text x="{bx + 42}" y="{by + 46}" class="lbl">Static EXP-010 score</text>')
    parts.append(f'<line x1="{bx + 178}" y1="{by + 42}" x2="{bx + 196}" y2="{by + 42}" stroke="{c_online}" stroke-width="2"/>')
    parts.append(f'<text x="{bx + 202}" y="{by + 46}" class="lbl">Online O(1) score</text>')
    parts.append(f'<line x1="{bx + 322}" y1="{by + 42}" x2="{bx + 340}" y2="{by + 42}" stroke="{c_thr}" stroke-width="1.5" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{bx + 346}" y="{by + 46}" class="lbl">Adaptive thr_q</text>')
    parts.append(f'<rect x="{bx + 448}" y="{by + 36}" width="14" height="10" fill="{c_anom}"/>')
    parts.append(f'<text x="{bx + 468}" y="{by + 46}" class="lbl">True anomaly episodes</text>')
    parts.append(f'<line x1="{bx + 610}" y1="{by + 36}" x2="{bx + 610}" y2="{by + 48}" stroke="{c_drift}" stroke-width="2"/>')
    parts.append(f'<text x="{bx + 618}" y="{by + 46}" class="lbl">Auto drift=1 trigger</text>')

    px0, py0, pw, ph = bx + 54, by + 62, bw_p - 76, 208
    n_total = len(chained_labels)
    y_max_log = 6.0  # log10(1 + 1,000,000)

    # Shade true anomaly episodes
    for ep_s, ep_e in dp.extract_anomaly_episodes(chained_labels):
        ex1 = px0 + (ep_s / float(n_total - 1)) * pw
        ex2 = px0 + (ep_e / float(n_total - 1)) * pw
        parts.append(
            f'<rect x="{ex1:.1f}" y="{py0}" width="{max(2.0, ex2 - ex1):.1f}" '
            f'height="{ph}" fill="{c_anom}" opacity="0.75"/>'
        )

    # Horizontal log-scale grid lines
    for lg in (0, 1, 2, 3, 4, 5, 6):
        yy = py0 + ph - (lg / y_max_log) * ph
        parts.append(
            f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="lbl">10^{lg}</text>'
        )

    # Segment boundaries (S1-Val | S3 | S2)
    n_s1v, n_s3, _ = seg_bounds
    for b_idx, b_lbl in ((n_s1v, "S3 Afternoon starts"), (n_s1v + n_s3, "S2 Pot=708 shift")):
        xx = px0 + (b_idx / float(n_total - 1)) * pw
        parts.append(
            f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" '
            'stroke="#334155" stroke-width="1.5" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{xx + 5:.1f}" y="{py0 + 13}" class="val">{b_lbl}</text>'
        )

    # Auto drift=1 vertical markers
    for d_idx in chained_online["metrics"]["drift_trigger_indices"]:
        xx = px0 + (d_idx / float(n_total - 1)) * pw
        parts.append(
            f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" '
            f'stroke="{c_drift}" stroke-width="2" opacity="0.85"/>'
        )

    import math

    log_stat = [math.log10(1.0 + max(0, int(v))) for v in chained_static["scores"]]
    log_onl = [math.log10(1.0 + max(0, int(v))) for v in chained_online["scores"]]
    log_thr = [math.log10(1.0 + max(0, int(v))) for v in chained_online["thrs"]]

    pts_stat = _svg_polyline(log_stat, px0, py0, pw, ph, y_max_log, stride=2)
    pts_onl = _svg_polyline(log_onl, px0, py0, pw, ph, y_max_log, stride=2)
    pts_thr = _svg_polyline(log_thr, px0, py0, pw, ph, y_max_log, stride=4)

    parts.append(
        f'<polyline fill="none" stroke="{c_static}" stroke-width="1.5" opacity="0.55" '
        f'points="{pts_stat}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="{c_online}" stroke-width="1.8" '
        f'points="{pts_onl}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="{c_thr}" stroke-width="1.5" stroke-dasharray="6,3" '
        f'points="{pts_thr}"/>'
    )

    parts.append(
        f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 28}" text-anchor="middle" class="lbl">'
        f'Sample index (5 s cadence, total {n_total} samples ~= {n_total * 5 / 3600.0:.2f} hours) | '
        f'Auto drift triggers: {chained_online["metrics"]["drift_trigger_indices"]}</text>'
    )
    parts.append("</svg>")

    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path


def main() -> None:
    weights_path = ML_DIR / "reports" / "weights" / "qat_ae_weights.json"
    golden_path = ML_DIR / "export" / "golden_vectors.json"
    raw_dir = ML_DIR / "data" / "raw"
    metrics_dir = ML_DIR / "reports" / "metrics"
    figures_dir = ML_DIR / "reports" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    wdata = json.loads(weights_path.read_text(encoding="utf-8"))
    gdata = json.loads(golden_path.read_text(encoding="utf-8"))
    scaler = dp.RegularizedStandardScaler.from_dict(wdata["scaler"])

    s1_rows = dp.load_session_csv(raw_dir / "session_20261217_075427.csv")
    s2_rows = dp.load_session_csv(raw_dir / "session_20261217_095744.csv")
    s3_rows = dp.load_session_csv(raw_dir / "session_20261217_134448.csv")

    _, s1_val_rows = dp.chronological_normal_split(s1_rows, train_ratio=0.80)
    z_val = scaler.transform(dp.extract_feature_matrix(s1_val_rows))

    # Quantize EXP-010 (AE-Small QAT-INT8) strictly on S1-Val normal
    q_model = qeng.quantize_model_ptq(wdata["models"]["EXP-010"], z_val)
    static_mean_q8 = ocal.mean_floats_to_q8(scaler.means_)
    inv_scale_q10 = ocal.compute_inv_scale_q10(
        scaler.effective_stds_, q_model["io_scale"]
    )
    static_thr_q = int(gdata["threshold_q"])  # 76

    # 1. Verify 5/5 bit-exact golden parity from raw adc_raw
    golden_ok = 0
    for idx, gv in enumerate(gdata["vectors"]):
        x_q_raw = ocal.scale_adc_to_xq_raw_q8(
            gv["adc_raw"], static_mean_q8, inv_scale_q10
        )
        res = ocal.int8_forward_from_xq_raw(q_model, x_q_raw)
        if res["score_q"] == gv["score_q"] and res["y_q_out"] == gv["y_q_out"]:
            golden_ok += 1
        else:
            raise AssertionError(
                f"Golden parity failed on vec #{idx}: got {res['score_q']} vs {gv['score_q']}"
            )
    print(f"[PARITY] Golden self-test from raw ADC (Q8 scaler): PASS {golden_ok}/5")

    # 2. Individual session replay: Static (EXP-010) vs Hybrid Online O(1) (EXP-012)
    sessions = {"S1": s1_rows, "S3": s3_rows, "S2": s2_rows}
    static_res: Dict[str, Dict[str, object]] = {}
    online_res: Dict[str, Dict[str, object]] = {}

    print("\n=== MODE A: Per-Session Cold-Start Replay (Static EXP-010 vs. Online O(1) EXP-012) ===")
    header = (
        f"{'Session':<8} {'Mode':<10} {'AUPRC':>7} {'SampleFPR':>10} {'FP':>5} "
        f"{'Ev/day':>8} {'EpRec':>7} {'Delay':>7} {'Drifts':>6}"
    )
    print(header)
    print("-" * len(header))
    for sname, rows in sessions.items():
        st = run_static_replay(
            q_model, static_mean_q8, inv_scale_q10, static_thr_q, rows
        )
        on = run_online_replay(q_model, inv_scale_q10, rows)
        static_res[sname] = st
        online_res[sname] = on
        for mode_lbl, m in (("Static", st["metrics"]), ("OnlineO1", on["metrics"])):
            dly = m["mean_detection_delay_sec"]
            dly_s = f"{dly:.1f}s" if dly is not None else "N/A"
            drifts_n = m.get("drift_triggers", 0)
            print(
                f"{sname:<8} {mode_lbl:<10} {m['auprc']:>7.4f} "
                f"{100.0 * m['sample_fpr']:>9.2f}% {m['fp']:>5d} "
                f"{m['false_alert_events_per_day']:>8.1f} "
                f"{m['detected_episodes']:>3d}/{m['total_episodes']:<3d} "
                f"{dly_s:>7} {drifts_n:>6d}"
            )

    # 3. Continuous Chained Stream Replay (S1-Val -> S3 -> S2, zero reboots)
    chained_rows = list(s1_val_rows) + list(s3_rows) + list(s2_rows)
    chained_labels = dp.extract_labels(chained_rows)
    n_s1v, n_s3, n_s2 = len(s1_val_rows), len(s3_rows), len(s2_rows)

    chained_static = run_static_replay(
        q_model, static_mean_q8, inv_scale_q10, static_thr_q, chained_rows
    )
    chained_online = run_online_replay(
        q_model,
        inv_scale_q10,
        chained_rows,
        init_monitoring_mean_q8=static_mean_q8,
        init_monitoring_thr_q=ocal.DEFAULT_THR_FLOOR_Q,
    )

    # Compute per-segment metrics on the uninterrupted stream
    seg_slices = {
        "S1_val": (0, n_s1v),
        "S3_after_jump": (n_s1v, n_s1v + n_s3),
        "S2_after_pot_shift": (n_s1v + n_s3, n_s1v + n_s3 + n_s2),
    }
    chained_seg_metrics: Dict[str, Dict[str, object]] = {}
    print("\n=== MODE B: Continuous Chained Stream (S1-Val -> S3 -> S2, Zero Reboots) ===")
    for seg_name, (a, b) in seg_slices.items():
        y_seg = chained_labels[a:b]
        m_st = _evaluate_binary_predictions(
            y_seg, chained_static["preds"][a:b], chained_static["scores"][a:b]
        )
        m_on = _evaluate_binary_predictions(
            y_seg, chained_online["preds"][a:b], chained_online["scores"][a:b]
        )
        chained_seg_metrics[seg_name] = {"static": m_st, "online": m_on}
        print(
            f"{seg_name:<20} | Static SampleFPR={100.0 * m_st['sample_fpr']:5.1f}% "
            f"(FP={m_st['fp']:4d}, Ev/d={m_st['false_alert_events_per_day']:5.1f}) "
            f"-> Online SampleFPR={100.0 * m_on['sample_fpr']:5.1f}% "
            f"(FP={m_on['fp']:3d}, Ev/d={m_on['false_alert_events_per_day']:5.1f}, "
            f"Ep={m_on['detected_episodes']}/{m_on['total_episodes']})"
        )
    print(
        f"Chained Auto-Drift Triggers: {chained_online['metrics']['drift_triggers']} "
        f"at indices {chained_online['metrics']['drift_trigger_indices']} "
        f"(boundaries: S3@{n_s1v}, S2@{n_s1v + n_s3})"
    )

    # 4. Compact Hyperparameter Sensitivity Ablation on S3 & S2
    ablation: List[Dict[str, object]] = []
    for thr_fl in (1500, 2500, 3000, 3500):
        for sh in (3, 4, 5):
            r_s3 = run_online_replay(
                q_model, inv_scale_q10, s3_rows, ewma_shift=sh, thr_floor_q=thr_fl
            )["metrics"]
            r_s2 = run_online_replay(
                q_model, inv_scale_q10, s2_rows, ewma_shift=sh, thr_floor_q=thr_fl
            )["metrics"]
            ablation.append(
                {
                    "thr_floor_q": thr_fl,
                    "ewma_shift": sh,
                    "s3_auprc": r_s3["auprc"],
                    "s3_sample_fpr": r_s3["sample_fpr"],
                    "s3_fpr_day": r_s3["false_alert_events_per_day"],
                    "s3_ep_recall": r_s3["episode_recall"],
                    "s2_auprc": r_s2["auprc"],
                    "s2_sample_fpr": r_s2["sample_fpr"],
                    "s2_fpr_day": r_s2["false_alert_events_per_day"],
                    "s2_ep_recall": r_s2["episode_recall"],
                }
            )

    # 5. Export JSON report and pure-SVG comparison chart
    payload = {
        "experiment_id": "EXP-012",
        "phase": "Phase 3 - Milestone 3.1 (Offline Bit-Exact Replay)",
        "model_id": "EXP-010",
        "model_label": "AE_SMALL_QAT_INT8",
        "golden_parity_passed": f"{golden_ok}/5",
        "static_threshold_q": static_thr_q,
        "calibrator_config": {
            "n_welford": ocal.DEFAULT_N_WELFORD,
            "warmup_skip": ocal.DEFAULT_WARMUP_SKIP,
            "ewma_shift": ocal.DEFAULT_EWMA_SHIFT,
            "k_sigma": ocal.DEFAULT_K_SIGMA,
            "thr_floor_q": ocal.DEFAULT_THR_FLOOR_Q,
            "k_drift": ocal.DEFAULT_K_DRIFT,
            "estimated_c_struct_sram_bytes": 47,
        },
        "mode_a_per_session": {
            sname: {
                "static": static_res[sname]["metrics"],
                "online_o1": online_res[sname]["metrics"],
            }
            for sname in ("S1", "S3", "S2")
        },
        "mode_b_chained_stream": {
            "boundaries": {"s3_start": n_s1v, "s2_start": n_s1v + n_s3, "total": len(chained_rows)},
            "overall_static": chained_static["metrics"],
            "overall_online_o1": chained_online["metrics"],
            "per_segment": chained_seg_metrics,
        },
        "sensitivity_ablation": ablation,
    }

    metrics_out = metrics_dir / "exp012_online_replay_metrics.json"
    metrics_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    svg_out = generate_comparison_svg(
        static_sessions=static_res,
        online_sessions=online_res,
        chained_static=chained_static,
        chained_online=chained_online,
        chained_labels=chained_labels,
        seg_bounds=(n_s1v, n_s3, n_s2),
        output_path=figures_dir / "09_online_calibration_before_after.svg",
    )

    print(f"\n[SAVED] Metrics JSON : {metrics_out}")
    print(f"[SAVED] SVG Figure   : {svg_out}")


if __name__ == "__main__":
    main()
