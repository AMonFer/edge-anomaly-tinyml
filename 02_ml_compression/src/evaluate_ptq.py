"""Reproducible local CLI script for Milestone 4 bit-exact PTQ-INT8 evaluation.

Runs strictly on pure Python 3.8+ standard library (zero external dependencies)
using the exported FP32 weights from Milestone 3 and the Phase 1 raw CSVs.

Usage (from repository root):
    .\\.venv\\Scripts\\python.exe 02_ml_compression/src/evaluate_ptq.py
"""

import json
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
ML_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_pipeline as dp  # noqa: E402
import int8_engine as qeng  # noqa: E402
import metrics_eval as me  # noqa: E402


def main() -> None:
    weights_path = ML_DIR / "reports" / "weights" / "fp32_ae_weights.json"
    raw_dir = ML_DIR / "data" / "raw"

    wdata = json.loads(weights_path.read_text(encoding="utf-8"))
    scaler = dp.RegularizedStandardScaler.from_dict(wdata["scaler"])

    s1_rows = dp.load_session_csv(raw_dir / "session_20261217_075427.csv")
    s2_rows = dp.load_session_csv(raw_dir / "session_20261217_095744.csv")
    s3_rows = dp.load_session_csv(raw_dir / "session_20261217_134448.csv")

    _, s1_val_rows = dp.chronological_normal_split(s1_rows, train_ratio=0.80)
    Z_val = scaler.transform(dp.extract_feature_matrix(s1_val_rows))
    Z_s3 = scaler.transform(dp.extract_feature_matrix(s3_rows))
    y_s3 = dp.extract_labels(s3_rows)
    Z_s2 = scaler.transform(dp.extract_feature_matrix(s2_rows))
    y_s2 = dp.extract_labels(s2_rows)

    mapping = [
        ("EXP-003", "EXP-006", "AE-Micro"),
        ("EXP-004", "EXP-007", "AE-Small"),
        ("EXP-005", "EXP-008", "AE-Medium"),
    ]

    print("=== Bit-Exact PTQ-INT8 Evaluation (Calibrated strictly on S1-Val normal) ===")
    for fp_id, q_id, label in mapping:
        fp_model = wdata["models"][fp_id]

        # Reference FP32 MSE scores
        fp_s3 = [
            sum(
                (a - b) ** 2
                for a, b in zip(z, qeng.fp32_forward_with_activations(fp_model["layers"], z)[0])
            )
            / 6.0
            for z in Z_s3
        ]
        fp_s2 = [
            sum(
                (a - b) ** 2
                for a, b in zip(z, qeng.fp32_forward_with_activations(fp_model["layers"], z)[0])
            )
            / 6.0
            for z in Z_s2
        ]
        ap_fp_s3 = me.compute_auprc(y_s3, fp_s3)
        ap_fp_s2 = me.compute_auprc(y_s2, fp_s2)

        # Static PTQ calibrated strictly on Z_val (S1-Val normal)
        q_model = qeng.quantize_model_ptq(fp_model, Z_val)
        q_val = [qeng.int8_forward_and_score(q_model, z)["score_q"] for z in Z_val]
        q_s3 = [qeng.int8_forward_and_score(q_model, z)["score_q"] for z in Z_s3]
        q_s2 = [qeng.int8_forward_and_score(q_model, z)["score_q"] for z in Z_s2]

        ap_q_s3 = me.compute_auprc(y_s3, q_s3)
        ap_q_s2 = me.compute_auprc(y_s2, q_s2)

        thr_mad = me.calibrate_unsupervised_threshold(q_val, method="mad", mad_k=6.0)
        thr_q995 = me.calibrate_unsupervised_threshold(q_val, method="quantile", q=0.995)
        op_s3_mad = me.evaluate_operational_metrics(
            y_s3, q_s3, threshold=thr_mad, sample_period_sec=5.0
        )
        op_s3_q = me.evaluate_operational_metrics(
            y_s3, q_s3, threshold=thr_q995, sample_period_sec=5.0
        )

        print(
            f"[{q_id}] {label:9s} PTQ-INT8 | "
            f"Flash={q_model['flash_bytes_progmem']:4d}B SRAM={q_model['sram_bytes_buffers']:2d}B | "
            f"S3: FP32={ap_fp_s3:.4f} -> INT8={ap_q_s3:.4f} (dAUPRC={ap_q_s3 - ap_fp_s3:+.4f}) | "
            f"mad_k6 FPR/d={op_s3_mad['false_alert_events_per_day']:5.1f} Ep={op_s3_mad['detected_episodes']}/9 | "
            f"q995 FPR/d={op_s3_q['false_alert_events_per_day']:5.1f} Ep={op_s3_q['detected_episodes']}/9 | "
            f"S2: FP32={ap_fp_s2:.4f} -> INT8={ap_q_s2:.4f} (dAUPRC={ap_q_s2 - ap_fp_s2:+.4f})"
        )


if __name__ == "__main__":
    main()
