"""Reproducible CLI script to export the winning INT8 model to a PROGMEM C header.

Reads Milestone 5 QAT weights (`qat_ae_weights.json`), quantizes the selected
Pareto champion (`EXP-010`, AE-Small QAT-INT8) through the bit-exact integer
engine, verifies operational parity on S3 and S2, and exports:
  - 02_ml_compression/export/autoencoder_int8_params.h
  - 02_ml_compression/export/golden_vectors.json

Usage (from repository root):
    .\\.venv\\Scripts\\python.exe 02_ml_compression/src/export_int8_header.py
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


def main(model_id: str = "EXP-010", model_label: str = "AE_SMALL_QAT_INT8") -> None:
    weights_path = ML_DIR / "reports" / "weights" / "qat_ae_weights.json"
    raw_dir = ML_DIR / "data" / "raw"
    export_dir = ML_DIR / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Missing {weights_path}. Run Block 5 of Notebook 03 in Colab and "
            "unpack hito5_artifacts.zip into 02_ml_compression/reports/."
        )

    wdata = json.loads(weights_path.read_text(encoding="utf-8"))
    scaler_dict = wdata["scaler"]
    scaler = dp.RegularizedStandardScaler.from_dict(scaler_dict)
    fp_model = wdata["models"][model_id]

    # Load Phase 1 sessions with strict zero leakage
    s1_rows = dp.load_session_csv(raw_dir / "session_20261217_075427.csv")
    s2_rows = dp.load_session_csv(raw_dir / "session_20261217_095744.csv")
    s3_rows = dp.load_session_csv(raw_dir / "session_20261217_134448.csv")

    _, s1_val_rows = dp.chronological_normal_split(s1_rows, train_ratio=0.80)
    X_val = dp.extract_feature_matrix(s1_val_rows)
    Z_val = scaler.transform(X_val)

    X_s3 = dp.extract_feature_matrix(s3_rows)
    Z_s3 = scaler.transform(X_s3)
    y_s3 = dp.extract_labels(s3_rows)

    X_s2 = dp.extract_feature_matrix(s2_rows)
    Z_s2 = scaler.transform(X_s2)
    y_s2 = dp.extract_labels(s2_rows)

    # Quantize strictly on S1-Val normal
    q_model = qeng.quantize_model_ptq(fp_model, Z_val)

    q_val = [qeng.int8_forward_and_score(q_model, z)["score_q"] for z in Z_val]
    q_s3 = [qeng.int8_forward_and_score(q_model, z)["score_q"] for z in Z_s3]
    q_s2 = [qeng.int8_forward_and_score(q_model, z)["score_q"] for z in Z_s2]

    auprc_s3 = me.compute_auprc(y_s3, q_s3)
    auprc_s2 = me.compute_auprc(y_s2, q_s2)
    thr_mad_q = int(round(me.calibrate_unsupervised_threshold(q_val, method="mad", mad_k=6.0)))
    op_s3 = me.evaluate_operational_metrics(
        y_s3, q_s3, threshold=float(thr_mad_q), sample_period_sec=5.0
    )

    print(f"=== Exporting {model_label} ({model_id}) ===")
    print(
        f"Footprint : Flash PROGMEM={q_model['flash_bytes_progmem']} B "
        f"({100.0 * q_model['flash_bytes_progmem'] / 32768.0:.2f}% of 32 KB) | "
        f"SRAM buffers={q_model['sram_bytes_buffers']} B "
        f"({100.0 * q_model['sram_bytes_buffers'] / 1536.0:.2f}% of 1.5 KB budget)"
    )
    print(
        f"Verified  : S3 AUPRC={auprc_s3:.4f} | S2 AUPRC={auprc_s2:.4f} | "
        f"thr_mad_k6_q={thr_mad_q} | S3 FPR/day={op_s3['false_alert_events_per_day']:.1f} | "
        f"EpRecall={op_s3['detected_episodes']}/{op_s3['total_episodes']}"
    )

    # Select 5 real physical golden test vectors for Phase 3 bit-exact C parity
    eps_s3 = dp.extract_anomaly_episodes(y_s3)
    ep1_mid = (eps_s3[0][0] + eps_s3[0][1]) // 2  # Depressive anomaly in S3
    ep2_mid = (eps_s3[1][0] + eps_s3[1][1]) // 2  # Hyperactive anomaly in S3

    golden_specs = [
        ("S1_val_normal", X_val[10], Z_val[10], 0),
        ("S3_afternoon_normal", X_s3[10], Z_s3[10], 0),
        ("S3_ep1_depressive", X_s3[ep1_mid], Z_s3[ep1_mid], 1),
        ("S3_ep2_hyperactive", X_s3[ep2_mid], Z_s3[ep2_mid], 1),
        ("S2_domain_shift_normal", X_s2[10], Z_s2[10], 0),
    ]

    golden_vectors = []
    for name, x_adc, z_vec, true_lbl in golden_specs:
        res = qeng.int8_forward_and_score(q_model, z_vec)
        golden_vectors.append(
            {
                "name": name,
                "true_label": true_lbl,
                "adc_raw": [int(round(v)) for v in x_adc],
                "x_q_raw": res["x_q_raw"],
                "x_q_in": res["x_q_in"],
                "y_q_out": res["y_q_out"],
                "per_channel_sq_err_q": res["per_channel_sq_err_q"],
                "score_q": res["score_q"],
                "pred_is_anom": int(res["score_q"] > thr_mad_q),
            }
        )

    header_path = qeng.export_c_header(
        q_model=q_model,
        scaler_dict=scaler_dict,
        threshold_q=thr_mad_q,
        output_path=export_dir / "autoencoder_int8_params.h",
        model_label=model_label,
        golden_vectors=golden_vectors,
    )

    golden_path = export_dir / "golden_vectors.json"
    golden_path.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "model_label": model_label,
                "io_scale": q_model["io_scale"],
                "threshold_q": thr_mad_q,
                "vectors": golden_vectors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Generated : {header_path} ({header_path.stat().st_size} bytes)")
    print(f"Generated : {golden_path} ({golden_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
