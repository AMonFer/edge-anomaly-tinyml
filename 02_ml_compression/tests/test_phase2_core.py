"""Unit tests for Phase 2 core modules (data_pipeline and metrics_eval)."""

from pathlib import Path
import sys
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_pipeline  # noqa: E402
import metrics_eval  # noqa: E402

SAMPLE_CSV = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample"
    / "smoke_20261216_150010.csv"
)


class TestDataPipeline(unittest.TestCase):
    def test_load_sample_csv_schema_and_counts(self):
        rows = data_pipeline.load_session_csv(SAMPLE_CSV)
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0]["temp_mcu_raw"], 305)
        self.assertEqual(rows[-1]["btn_anomaly"], 1)

    def test_chronological_normal_split_has_zero_anomalies_and_preserves_order(self):
        rows = data_pipeline.load_session_csv(SAMPLE_CSV)
        # smoke CSV has 8 normal rows and 4 anomaly rows
        train_rows, val_rows = data_pipeline.chronological_normal_split(
            rows, train_ratio=0.75
        )
        self.assertEqual(len(train_rows), 6)
        self.assertEqual(len(val_rows), 2)
        self.assertTrue(all(r["btn_anomaly"] == 0 for r in train_rows))
        self.assertTrue(all(r["btn_anomaly"] == 0 for r in val_rows))
        # Strict chronological order: every val timestamp > last train timestamp
        self.assertGreater(val_rows[0]["timestamp_ms"], train_rows[-1]["timestamp_ms"])

    def test_extract_anomaly_episodes(self):
        labels = [0, 1, 1, 1, 0, 0, 1, 0, 1, 1]
        self.assertEqual(
            data_pipeline.extract_anomaly_episodes(labels),
            [(1, 3), (6, 6), (8, 9)],
        )
        self.assertEqual(data_pipeline.extract_anomaly_episodes([0, 0, 0]), [])

    def test_regularized_scaler_applies_sigma_floor_and_blocks_leakage(self):
        # Channel 0 (temp) and Channel 5 (pot) are quasi-constant; Channels 1..4 vary widely
        X_normal = [
            [303, 750, 700, 600, 560, 400],
            [304, 770, 730, 620, 580, 401],
            [303, 790, 760, 640, 600, 400],
            [304, 810, 790, 660, 620, 401],
        ]
        # Leakage guard must reject anomaly rows
        with self.assertRaises(ValueError):
            data_pipeline.RegularizedStandardScaler(sigma_floor=10.0).fit(
                X_normal, labels=[0, 0, 1, 0]
            )

        scaler = data_pipeline.RegularizedStandardScaler(sigma_floor=10.0).fit(
            X_normal, labels=[0, 0, 0, 0]
        )
        # temp (sd=0.5) and pot (sd=0.5) must be floored to 10.0
        self.assertTrue(scaler.floored_mask_[0])
        self.assertTrue(scaler.floored_mask_[5])
        self.assertEqual(scaler.effective_stds_[0], 10.0)
        self.assertEqual(scaler.effective_stds_[5], 10.0)
        # light channels (sd > 20) keep their true std
        self.assertFalse(scaler.floored_mask_[1])
        self.assertGreater(scaler.effective_stds_[1], 20.0)

        # Under S2-like domain shift (pot=708), z_pot is ~30.75 instead of ~615
        z_shift = scaler.transform([[308, 780, 745, 630, 590, 708]])[0]
        self.assertAlmostEqual(z_shift[0], (308.0 - 303.5) / 10.0, places=6)
        self.assertAlmostEqual(z_shift[5], (708.0 - 400.5) / 10.0, places=6)

        # Round-trip serialization and inverse_transform
        restored = data_pipeline.RegularizedStandardScaler.from_dict(scaler.to_dict())
        recovered = restored.inverse_transform(restored.transform(X_normal))
        for orig_row, rec_row in zip(X_normal, recovered):
            for a, b in zip(orig_row, rec_row):
                self.assertAlmostEqual(a, b, places=6)


class TestMetricsEval(unittest.TestCase):
    def test_compute_auprc_perfect_and_tied_scores(self):
        # Perfect ranking -> AUPRC == 1.0
        y_true = [0, 0, 1, 1]
        scores = [0.1, 0.2, 0.8, 0.9]
        self.assertAlmostEqual(metrics_eval.compute_auprc(y_true, scores), 1.0, places=9)

        # All scores tied -> single step with precision = prevalence = 0.5, recall = 1.0
        tied_scores = [5.0, 5.0, 5.0, 5.0]
        self.assertAlmostEqual(
            metrics_eval.compute_auprc(y_true, tied_scores), 0.5, places=9
        )

    def test_unsupervised_threshold_calibration(self):
        val_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        thr_q = metrics_eval.calibrate_unsupervised_threshold(
            val_scores, method="quantile", q=0.90
        )
        self.assertAlmostEqual(thr_q, 0.91, places=6)

        # MAD on symmetric values: median=0.55, MAD=0.25 -> sigma_mad=1.4826*0.25=0.37065
        thr_mad = metrics_eval.calibrate_unsupervised_threshold(
            val_scores, method="mad", mad_k=4.0
        )
        self.assertAlmostEqual(thr_mad, 0.55 + 4.0 * 1.4826 * 0.25, places=6)

    def test_operational_metrics_distinguishes_samples_vs_events_and_delays(self):
        # 12 samples at 5s cadence:
        # Normal indices: 0,1,2,3, 7,8,9,10 (8 normal samples = 40s = 40/86400 days)
        # Episode 1: indices 4..6 (detected at idx 5 -> 5s delay)
        # Episode 2: index 11 (missed)
        # False positives on normal: indices 1,2 (2 samples, but 1 contiguous alert event!)
        y_true = [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1]
        scores = [0.1, 2.0, 2.5, 0.1, 0.2, 3.0, 3.5, 0.1, 0.1, 0.1, 0.1, 0.4]
        res = metrics_eval.evaluate_operational_metrics(
            y_true, scores, threshold=1.0, sample_period_sec=5.0
        )
        self.assertEqual(res["tp"], 2)
        self.assertEqual(res["fp"], 2)
        self.assertEqual(res["tn"], 6)
        self.assertEqual(res["fn"], 2)
        self.assertEqual(res["false_alert_events"], 1)
        # 2 samples FP vs 1 event FP -> samples/day is exactly 2x events/day
        self.assertAlmostEqual(
            res["false_positive_samples_per_day"],
            2.0 * res["false_alert_events_per_day"],
            places=6,
        )
        self.assertEqual(res["total_episodes"], 2)
        self.assertEqual(res["detected_episodes"], 1)
        self.assertAlmostEqual(res["episode_recall"], 0.5, places=6)
        self.assertAlmostEqual(res["mean_detection_delay_sec"], 5.0, places=6)

    def test_channel_error_attribution_sums_to_100(self):
        errs = [0.0, 1.0, 3.0, 6.0, 0.0, 0.0]
        pct = metrics_eval.channel_error_attribution(errs)
        self.assertAlmostEqual(sum(pct.values()), 100.0, places=6)
        self.assertAlmostEqual(pct["light3_raw"], 60.0, places=6)

        summary = metrics_eval.summarize_episode_attribution(
            [errs, errs], episodes=[(0, 1)]
        )
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["top_channel"], "light3_raw")


if __name__ == "__main__":
    unittest.main()
