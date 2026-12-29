"""Unit tests for Phase 3 Milestone 3.1 O(1) online calibration & integer engine."""

import json
import math
from pathlib import Path
import sys
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
ML_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_pipeline as dp  # noqa: E402
import int8_engine as qeng  # noqa: E402
import online_calibration as ocal  # noqa: E402


def _make_identity_like_q_model():
    """Minimal 2-layer INT8 autoencoder for fast deterministic unit tests."""
    fp32_model = {
        "dims": [6, 6, 6],
        "layers": [
            {
                "name": "enc1",
                "in_features": 6,
                "out_features": 6,
                "activation": "relu",
                "weight": [
                    [1.0 if i == j else 0.0 for j in range(6)]
                    for i in range(6)
                ],
                "bias": [0.0] * 6,
            },
            {
                "name": "dec1",
                "in_features": 6,
                "out_features": 6,
                "activation": "linear",
                "weight": [
                    [1.0 if i == j else 0.0 for j in range(6)]
                    for i in range(6)
                ],
                "bias": [0.0] * 6,
            },
        ],
    }
    z_calib = [
        [0.5, -0.5, 0.4, -0.4, 0.3, -0.3],
        [-0.5, 0.5, -0.4, 0.4, -0.3, 0.3],
        [0.1, 0.1, -0.1, -0.1, 0.05, -0.05],
    ]
    return qeng.quantize_model_ptq(fp32_model, z_calib)


class TestFixedPointPrimitives(unittest.TestCase):
    def test_c_div_trunc_matches_c99_semantics(self):
        self.assertEqual(ocal.c_div_trunc(7, 2), 3)
        self.assertEqual(ocal.c_div_trunc(-7, 2), -3)
        self.assertEqual(ocal.c_div_trunc(7, -2), -3)
        self.assertEqual(ocal.c_div_trunc(-7, -2), 3)
        self.assertEqual(ocal.c_div_trunc(-1, 5), 0)
        with self.assertRaises(ZeroDivisionError):
            ocal.c_div_trunc(10, 0)

    def test_isqrt32_matches_math_isqrt_across_edges(self):
        test_vals = [
            0,
            1,
            2,
            3,
            4,
            15,
            16,
            17,
            255,
            256,
            65535,
            65536,
            1_000_000,
            123_456_789,
            (1 << 31) - 1,
        ]
        for v in test_vals:
            self.assertEqual(ocal.isqrt32(v), math.isqrt(v))
        self.assertEqual(ocal.isqrt32(-50), 0)


class TestGoldenParityAndXAI(unittest.TestCase):
    def test_golden_vectors_bit_exact_from_raw_adc(self):
        """All 5 real Phase 2 golden vectors must match 0-bit diff from adc_raw."""
        weights_path = ML_DIR / "reports" / "weights" / "qat_ae_weights.json"
        golden_path = ML_DIR / "export" / "golden_vectors.json"
        raw_s1_path = ML_DIR / "data" / "raw" / "session_20261217_075427.csv"

        if not (weights_path.is_file() and golden_path.is_file() and raw_s1_path.is_file()):
            self.skipTest("Phase 2 exported artifacts or raw S1 CSV not present")

        wdata = json.loads(weights_path.read_text(encoding="utf-8"))
        gdata = json.loads(golden_path.read_text(encoding="utf-8"))
        scaler = dp.RegularizedStandardScaler.from_dict(wdata["scaler"])

        s1_rows = dp.load_session_csv(raw_s1_path)
        _, s1_val_rows = dp.chronological_normal_split(s1_rows, train_ratio=0.80)
        z_val = scaler.transform(dp.extract_feature_matrix(s1_val_rows))

        q_model = qeng.quantize_model_ptq(wdata["models"]["EXP-010"], z_val)
        mean_q8 = ocal.mean_floats_to_q8(scaler.means_)
        inv_scale_q10 = ocal.compute_inv_scale_q10(
            scaler.effective_stds_, q_model["io_scale"]
        )

        expected_scores = [9, 3166, 170167, 509363, 458450]
        for idx, gv in enumerate(gdata["vectors"]):
            x_q_raw = ocal.scale_adc_to_xq_raw_q8(gv["adc_raw"], mean_q8, inv_scale_q10)
            res = ocal.int8_forward_from_xq_raw(q_model, x_q_raw)

            self.assertEqual(res["x_q_raw"], gv["x_q_raw"], f"x_q_raw mismatch on vec #{idx}")
            self.assertEqual(res["x_q_in"], gv["x_q_in"], f"x_q_in mismatch on vec #{idx}")
            self.assertEqual(res["y_q_out"], gv["y_q_out"], f"y_q_out mismatch on vec #{idx}")
            self.assertEqual(
                res["per_channel_sq_err_q"],
                gv["per_channel_sq_err_q"],
                f"per_channel_sq_err_q mismatch on vec #{idx}",
            )
            self.assertEqual(res["score_q"], expected_scores[idx])
            self.assertEqual(res["score_q"], gv["score_q"])

            # Verify on-device integer XAI attribution on S2 Domain Shift vector (#4)
            if idx == 4:
                self.assertEqual(res["top_channel_name"], "pot_raw")
                self.assertEqual(res["top_channel_share_pct"], 99)


class TestHybridOnlineCalibratorO1(unittest.TestCase):
    def setUp(self):
        self.q_model = _make_identity_like_q_model()
        # Use realistic Q10 inverse scales similar to EXP-010
        self.inv_scale_q10 = [2257, 2257, 750, 1487, 1506, 2257]
        self.base_adc = [304, 750, 700, 600, 560, 400]

    def test_welford_cold_start_converges_and_transitions_to_monitoring(self):
        cal = ocal.HybridOnlineCalibratorO1(
            self.q_model,
            self.inv_scale_q10,
            n_welford=10,
            warmup_skip=2,
            ewma_shift=4,
            k_sigma=6,
            thr_floor_q=2500,
            k_drift=15,
        )

        for step_idx in range(10):
            # Alternate +/- 1 ADC around base_adc
            delta = 1 if (step_idx % 2 == 0) else -1
            sample = [v + delta for v in self.base_adc]
            out = cal.step(sample)
            self.assertEqual(out["is_calibrating"], 1)
            self.assertEqual(out["is_anom"], 0)
            self.assertEqual(out["drift"], 0)

        self.assertEqual(cal.state, ocal.STATE_MONITORING)
        self.assertGreaterEqual(cal.thr_q, 2500)
        for c in range(6):
            # Mean should match base_adc * 256 within 1 Q8 unit
            self.assertLessEqual(abs(cal.mean_q8[c] - (self.base_adc[c] << 8)), 2)

        # Next normal sample runs in MONITORING mode
        out_mon = cal.step(self.base_adc)
        self.assertEqual(out_mon["is_calibrating"], 0)
        self.assertEqual(out_mon["is_anom"], 0)

    def test_ewma_q8_tracks_smooth_drift_without_integer_deadzone(self):
        cal = ocal.HybridOnlineCalibratorO1(
            self.q_model,
            self.inv_scale_q10,
            n_welford=10,
            warmup_skip=2,
            ewma_shift=4,
            thr_floor_q=3000,
            k_drift=20,
        )
        cal.set_monitoring_baseline([v << 8 for v in self.base_adc], thr_q=3000)

        # Slowly ramp all channels by +1 ADC every 2 steps (far smaller than 2^4 = 16)
        cur = list(self.base_adc)
        for i in range(60):
            if i % 2 == 0:
                cur = [v + 1 for v in cur]
            out = cal.step(cur)
            self.assertEqual(out["is_anom"], 0)
            self.assertEqual(out["drift"], 0)

        # Q8 EWMA must have moved substantially toward cur (+30 ADC ramp)
        for c in range(6):
            tracked_adc = cal.mean_q8[c] >> 8
            self.assertGreater(tracked_adc, self.base_adc[c] + 15)

    def test_anti_poisoning_gate_freezes_baseline_during_anomaly_burst(self):
        cal = ocal.HybridOnlineCalibratorO1(
            self.q_model,
            self.inv_scale_q10,
            n_welford=10,
            warmup_skip=2,
            ewma_shift=4,
            thr_floor_q=2000,
            k_drift=25,
        )
        init_mean_q8 = [v << 8 for v in self.base_adc]
        cal.set_monitoring_baseline(init_mean_q8, thr_q=2000)

        # Inject a 15-sample severe shadow anomaly (< k_drift=25)
        shadow_adc = [304, 450, 350, 300, 280, 400]
        for step_num in range(1, 16):
            out = cal.step(shadow_adc)
            self.assertEqual(out["is_anom"], 1)
            self.assertEqual(out["drift"], 0)
            self.assertEqual(out["consec_anom"], step_num)
            # Baseline MUST remain bit-for-bit frozen (zero poisoning)
            self.assertEqual(cal.mean_q8, init_mean_q8)

        # Returning to normal immediately clears alert and resets consec_anom
        out_rec = cal.step(self.base_adc)
        self.assertEqual(out_rec["is_anom"], 0)
        self.assertEqual(out_rec["consec_anom"], 0)

    def test_persistent_drift_detector_auto_recovers_from_s2_pot_shift(self):
        cal = ocal.HybridOnlineCalibratorO1(
            self.q_model,
            self.inv_scale_q10,
            n_welford=12,
            warmup_skip=2,
            ewma_shift=4,
            thr_floor_q=2000,
            k_drift=15,
        )
        cal.set_monitoring_baseline([v << 8 for v in self.base_adc], thr_q=2000)

        # Shift potentiometer permanently from 400 -> 708 (S2 Domain Shift)
        shifted_adc = [304, 750, 700, 600, 560, 708]
        for step_num in range(1, 15):
            out = cal.step(shifted_adc)
            self.assertEqual(out["is_anom"], 1)
            self.assertEqual(out["drift"], 0)
            self.assertEqual(out["top_channel_name"], "pot_raw")

        # 15th consecutive anomalous sample triggers persistent drift = 1
        out_drift = cal.step(shifted_adc)
        self.assertEqual(out_drift["is_anom"], 1)
        self.assertEqual(out_drift["drift"], 1)
        self.assertEqual(cal.state, ocal.STATE_CALIBRATING)

        # Run n_welford=12 calibration samples on shifted regime
        for _ in range(12):
            out_cal = cal.step(shifted_adc)
            self.assertEqual(out_cal["is_calibrating"], 1)
            self.assertEqual(out_cal["is_anom"], 0)

        self.assertEqual(cal.state, ocal.STATE_MONITORING)
        self.assertEqual(cal.mean_q8[5] >> 8, 708)

        # Shifted regime is now accepted as normal (alarm extinguished)
        out_post = cal.step(shifted_adc)
        self.assertEqual(out_post["is_calibrating"], 0)
        self.assertEqual(out_post["is_anom"], 0)
        self.assertEqual(out_post["drift"], 0)

    def test_manual_d3_recalibration_resets_immediately(self):
        cal = ocal.HybridOnlineCalibratorO1(
            self.q_model,
            self.inv_scale_q10,
            n_welford=8,
            warmup_skip=2,
            ewma_shift=4,
            thr_floor_q=2000,
            k_drift=30,
        )
        cal.set_monitoring_baseline([v << 8 for v in self.base_adc], thr_q=2000)
        new_regime = [308, 820, 790, 670, 640, 708]

        # Simulate pressing D3 button / sending Serial 'C'
        cal.reset_calibration()
        self.assertEqual(cal.state, ocal.STATE_CALIBRATING)

        for _ in range(8):
            out = cal.step(new_regime)
            self.assertEqual(out["is_calibrating"], 1)

        self.assertEqual(cal.state, ocal.STATE_MONITORING)
        out_post = cal.step(new_regime)
        self.assertEqual(out_post["is_anom"], 0)
        self.assertEqual(cal.mean_q8[5] >> 8, 708)


if __name__ == "__main__":
    unittest.main()
