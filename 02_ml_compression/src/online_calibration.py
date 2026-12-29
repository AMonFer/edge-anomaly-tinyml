"""Bit-exact O(1) online statistical calibration and integer inference engine.

Phase 3 core module. Designed as a 1-to-1 specification of the bare-metal
C/C++ AVR firmware (`tinyml_int8_infer.h` + `online_calib_o1.h`) executing on
the FPU-less ATmega328P (Arduino UNO: 2 KB SRAM, 32 KB Flash, 16 MHz).

Key mathematical guarantees:
  1. Q8 fixed-point online channel means (`mean_q8[c] = adc * 256` in int32_t):
     - Eliminates integer truncation dead-zones in slow bit-shift EWMA updates.
     - Matches all 5 Phase 2 golden vectors bit-for-bit directly from 10-bit
       `adc_raw` using pure int32_t arithmetic (`>> 18`, zero float, zero int64
       in input scaling).
  2. Hybrid O(1) state machine (~47 B SRAM in C):
     - CALIBRATING: O(1) Welford running mean on `mean_q8[6]` and O(1) Welford
       mean/variance on `score_q`, setting `thr_q = max(thr_floor_q, mu + k*sd)`
       via deterministic integer square root `isqrt32()`.
     - MONITORING: Anti-poisoning gate (`is_anom == 0` -> sign-aware bit-shift
       EWMA `>> ewma_shift`; `is_anom == 1` -> baseline frozen) plus persistent
       drift detector (`consec_anom >= k_drift` -> `drift = 1` and automatic
       re-entry into CALIBRATING).
"""

from typing import Dict, List, Sequence, Tuple

from data_pipeline import FEATURE_COLS
from int8_engine import (
    INT8_MAX,
    INT8_MIN,
    INT16_MAX,
    INT16_MIN,
    INT32_MAX,
    INT32_MIN,
    clamp_int,
    requantize_fixed_point,
    round_half_away_from_zero,
)

# Fixed-point scaling constants matching `autoencoder_int8_params.h`
Q8_SHIFT: int = 8
Q8_ONE: int = 1 << Q8_SHIFT  # 256
INV_SCALE_Q10_SHIFT: int = 10
SCALE_PROD_SHIFT: int = Q8_SHIFT + INV_SCALE_Q10_SHIFT  # 18
SCALE_PROD_HALF: int = 1 << (SCALE_PROD_SHIFT - 1)  # 131072

# Calibrator finite-state machine states
STATE_CALIBRATING: int = 0
STATE_MONITORING: int = 1

# Empirically backed Phase 3 defaults (5 s sample period)
DEFAULT_N_WELFORD: int = 20        # 100 s cold-start / recalibration window
DEFAULT_WARMUP_SKIP: int = 4       # Skip first 4 samples for unbiased score M2
DEFAULT_EWMA_SHIFT: int = 4        # alpha = 1 / 2^4 = 1/16 per normal sample
DEFAULT_K_SIGMA: int = 6           # mu_score + 6 * sigma_score threshold rule
DEFAULT_THR_FLOOR_Q: int = 3000    # ~2.2 sigma single-channel innovation floor
DEFAULT_K_DRIFT: int = 30          # 150 s continuous alert -> persistent drift


def c_div_trunc(num: int, den: int) -> int:
    """Exact integer division truncating toward zero (matches C99/AVR '/')."""
    if den == 0:
        raise ZeroDivisionError("Division by zero in c_div_trunc")
    q = abs(int(num)) // abs(int(den))
    if (num < 0) ^ (den < 0):
        return -q
    return q


def isqrt32(val: int) -> int:
    """Deterministic bit-shift integer square root for non-negative int32 values.

    Mirrors the exact AVR C restoring square-root routine (zero float, zero libm).
    Returns floor(sqrt(val)).
    """
    n = int(val)
    if n <= 0:
        return 0
    if n > INT32_MAX:
        raise OverflowError(f"isqrt32 input exceeds INT32_MAX: {n}")

    res = 0
    bit = 1 << 30  # Highest power of 4 <= INT32_MAX
    while bit > n:
        bit >>= 2

    while bit != 0:
        if n >= res + bit:
            n -= res + bit
            res = (res >> 1) + bit
        else:
            res >>= 1
        bit >>= 2

    return res


def mean_floats_to_q8(means: Sequence[float]) -> List[int]:
    """Convert float ADC channel means into Q8 int32_t fixed-point values."""
    return [round_half_away_from_zero(float(m) * float(Q8_ONE)) for m in means]


def compute_inv_scale_q10(
    effective_stds: Sequence[float],
    io_scale: float,
) -> List[int]:
    """Compute Q10 inverse scale factors matching `export_c_header` in Phase 2."""
    scale_num = float(1 << INV_SCALE_Q10_SHIFT)
    return [
        round_half_away_from_zero(scale_num / (float(sd) * float(io_scale)))
        for sd in effective_stds
    ]


def scale_adc_to_xq_raw_q8(
    adc_raw: Sequence[int],
    mean_q8: Sequence[int],
    inv_scale_q10: Sequence[int],
) -> List[int]:
    """Scale raw 10-bit ADC counts to unclipped int16 x_q_raw in pure int32 math.

    Computes round((((adc[c] << 8) - mean_q8[c]) * inv_scale_q10[c]) / 2^18)
    with sign-aware rounding away from zero.
    """
    n_ch = len(inv_scale_q10)
    if len(adc_raw) != n_ch or len(mean_q8) != n_ch:
        raise ValueError(
            f"Channel mismatch: adc={len(adc_raw)}, mean_q8={len(mean_q8)}, "
            f"inv_scale_q10={n_ch}"
        )

    x_q_raw: List[int] = []
    for c in range(n_ch):
        diff_q8 = (int(adc_raw[c]) << Q8_SHIFT) - int(mean_q8[c])
        prod = diff_q8 * int(inv_scale_q10[c])
        if not (INT32_MIN <= prod <= INT32_MAX):
            raise OverflowError(
                f"INT32 overflow in input scaling on channel {c}: prod={prod}"
            )
        if prod >= 0:
            q = (prod + SCALE_PROD_HALF) >> SCALE_PROD_SHIFT
        else:
            q = -(((-prod) + SCALE_PROD_HALF) >> SCALE_PROD_SHIFT)
        x_q_raw.append(clamp_int(q, INT16_MIN, INT16_MAX))

    return x_q_raw


def compute_xai_attribution_int(
    per_channel_sq_err_q: Sequence[int],
    score_q: int,
) -> Tuple[int, int]:
    """Identify top contributing sensor channel and integer percentage share.

    Pure integer attribution suitable for ATmega328P serial diagnostics:
    `# XAI top=<channel> share=<pct>%`.
    """
    if not per_channel_sq_err_q:
        return 0, 0

    top_idx = 0
    top_err = int(per_channel_sq_err_q[0])
    for idx in range(1, len(per_channel_sq_err_q)):
        err_val = int(per_channel_sq_err_q[idx])
        if err_val > top_err:
            top_err = err_val
            top_idx = idx

    if score_q <= 0 or top_err <= 0:
        return top_idx, 0

    share_pct = (top_err * 100) // int(score_q)
    return top_idx, clamp_int(share_pct, 0, 100)


def int8_forward_from_xq_raw(
    q_model: Dict[str, object],
    x_q_raw: Sequence[int],
    channel_names: Sequence[str] = FEATURE_COLS,
) -> Dict[str, object]:
    """Run zero-float INT8 forward pass directly from unclipped int16 x_q_raw.

    Mirrors 1-to-1 the C function `ae_infer_from_xq_raw()` in Phase 3 firmware.
    """
    x_raw_list = [clamp_int(int(v), INT16_MIN, INT16_MAX) for v in x_q_raw]
    x_q_in = [clamp_int(v, INT8_MIN, INT8_MAX) for v in x_raw_list]
    cur = list(x_q_in)

    for layer in q_model["layers"]:
        w_q = layer["weight_q"]
        b_q = layer["bias_q"]
        zp_in = int(layer["input_zero_point"])
        zp_out = int(layer["output_zero_point"])
        m0 = int(layer["m0"])
        shift = int(layer["shift"])
        act = str(layer["activation"])

        nxt: List[int] = []
        for out_idx, w_row in enumerate(w_q):
            acc = int(b_q[out_idx])
            for in_idx, w_val in enumerate(w_row):
                acc += (cur[in_idx] - zp_in) * int(w_val)

            if not (INT32_MIN <= acc <= INT32_MAX):
                raise OverflowError(
                    f"INT32 accumulator overflow in layer {layer['name']}: {acc}"
                )

            y_q = requantize_fixed_point(acc, m0, shift, zp_out)
            if act == "relu" and y_q < zp_out:
                y_q = zp_out
            nxt.append(y_q)

        cur = nxt

    per_ch_sq_err_q: List[int] = []
    score_q = 0
    for x_r, y_r in zip(x_raw_list, cur):
        diff = int(x_r) - int(y_r)
        sq = diff * diff
        per_ch_sq_err_q.append(sq)
        score_q += sq

    if not (INT32_MIN <= score_q <= INT32_MAX):
        raise OverflowError(f"INT32 anomaly score overflow: {score_q}")

    top_idx, top_share_pct = compute_xai_attribution_int(per_ch_sq_err_q, score_q)
    top_name = str(channel_names[top_idx]) if top_idx < len(channel_names) else f"ch{top_idx}"

    return {
        "x_q_raw": x_raw_list,
        "x_q_in": x_q_in,
        "y_q_out": cur,
        "per_channel_sq_err_q": per_ch_sq_err_q,
        "score_q": score_q,
        "top_channel_idx": top_idx,
        "top_channel_name": top_name,
        "top_channel_share_pct": top_share_pct,
    }


class HybridOnlineCalibratorO1:
    """O(1) fixed-point online statistical calibrator for INT8 edge anomaly detection.

    Combines:
      1. Welford cold-start / manual (`D3`) / drift-triggered calibration window
         for channel means (`mean_q8`) and adaptive threshold (`thr_q`).
      2. Gated fixed-point bit-shift EWMA (`is_anom == 0` only) to track smooth
         circadian drift without baseline poisoning during real anomaly episodes.
      3. Persistent drift detector (`consec_anom >= k_drift`) to escape sudden,
         sustained domain shifts (e.g., potentiometer shift `400 -> 708`).
    """

    def __init__(
        self,
        q_model: Dict[str, object],
        inv_scale_q10: Sequence[int],
        n_welford: int = DEFAULT_N_WELFORD,
        warmup_skip: int = DEFAULT_WARMUP_SKIP,
        ewma_shift: int = DEFAULT_EWMA_SHIFT,
        k_sigma: int = DEFAULT_K_SIGMA,
        thr_floor_q: int = DEFAULT_THR_FLOOR_Q,
        k_drift: int = DEFAULT_K_DRIFT,
        channel_names: Sequence[str] = FEATURE_COLS,
    ) -> None:
        if n_welford < 2:
            raise ValueError(f"n_welford must be >= 2, got {n_welford}")
        if not (0 <= warmup_skip < n_welford - 1):
            raise ValueError(
                f"warmup_skip must be in [0, n_welford - 2], got {warmup_skip}"
            )
        if not (1 <= ewma_shift <= 10):
            raise ValueError(f"ewma_shift must be in [1, 10], got {ewma_shift}")
        if k_sigma < 0:
            raise ValueError(f"k_sigma must be >= 0, got {k_sigma}")
        if thr_floor_q < 0:
            raise ValueError(f"thr_floor_q must be >= 0, got {thr_floor_q}")
        if k_drift < 1:
            raise ValueError(f"k_drift must be >= 1, got {k_drift}")

        self.q_model = q_model
        self.inv_scale_q10: List[int] = [int(v) for v in inv_scale_q10]
        self.n_channels: int = len(self.inv_scale_q10)
        self.channel_names: Tuple[str, ...] = tuple(channel_names)

        self.n_welford: int = int(n_welford)
        self.warmup_skip: int = int(warmup_skip)
        self.ewma_shift: int = int(ewma_shift)
        self.k_sigma: int = int(k_sigma)
        self.thr_floor_q: int = int(thr_floor_q)
        self.k_drift: int = int(k_drift)

        # Strictly O(1) runtime state (47 bytes in C `struct OnlineCalibO1`)
        self.mean_q8: List[int] = [0] * self.n_channels
        self.cal_count: int = 0
        self.score_mean: int = 0
        self.score_m2: int = 0
        self.score_count: int = 0
        self.thr_q: int = self.thr_floor_q
        self.consec_anom: int = 0
        self.state: int = STATE_CALIBRATING

    def reset_calibration(self) -> None:
        """Enter CALIBRATING state (boot, manual D3/'C', or persistent drift)."""
        self.mean_q8 = [0] * self.n_channels
        self.cal_count = 0
        self.score_mean = 0
        self.score_m2 = 0
        self.score_count = 0
        self.consec_anom = 0
        self.state = STATE_CALIBRATING

    def set_monitoring_baseline(
        self,
        mean_q8: Sequence[int],
        thr_q: int,
    ) -> None:
        """Load a pre-calibrated baseline and enter MONITORING immediately.

        Useful for continuous multi-session replay (starting from S1 morning
        baseline without a reboot) and deterministic unit testing.
        """
        if len(mean_q8) != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} mean_q8 entries, got {len(mean_q8)}"
            )
        self.mean_q8 = [int(v) for v in mean_q8]
        self.thr_q = max(int(thr_q), 0)
        self.cal_count = self.n_welford
        self.score_mean = 0
        self.score_m2 = 0
        self.score_count = 0
        self.consec_anom = 0
        self.state = STATE_MONITORING

    def _update_welford_channels(self, adc_raw: Sequence[int]) -> None:
        """Update O(1) Welford running means in Q8 fixed-point."""
        for c in range(self.n_channels):
            x_q8 = int(adc_raw[c]) << Q8_SHIFT
            delta_q8 = x_q8 - self.mean_q8[c]
            self.mean_q8[c] += c_div_trunc(delta_q8, self.cal_count)

    def _update_ewma_channels(self, adc_raw: Sequence[int]) -> None:
        """Update Q8 channel means via sign-aware bit-shift EWMA (alpha = 2^-shift)."""
        sh = self.ewma_shift
        for c in range(self.n_channels):
            diff_q8 = (int(adc_raw[c]) << Q8_SHIFT) - self.mean_q8[c]
            if diff_q8 >= 0:
                step_val = diff_q8 >> sh
            else:
                step_val = -((-diff_q8) >> sh)
            self.mean_q8[c] += step_val

    def step(self, adc_raw: Sequence[int]) -> Dict[str, object]:
        """Process one 6-channel raw ADC sample and return telemetry + state."""
        if len(adc_raw) != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} ADC channels, got {len(adc_raw)}"
            )

        if self.state == STATE_CALIBRATING:
            self.cal_count += 1
            self._update_welford_channels(adc_raw)

            x_q_raw = scale_adc_to_xq_raw_q8(
                adc_raw, self.mean_q8, self.inv_scale_q10
            )
            inf = int8_forward_from_xq_raw(
                self.q_model, x_q_raw, channel_names=self.channel_names
            )
            score_q = int(inf["score_q"])

            # Accumulate O(1) Welford mean and M2 on post-warmup calibration scores
            if self.cal_count > self.warmup_skip:
                self.score_count += 1
                delta = score_q - self.score_mean
                self.score_mean += c_div_trunc(delta, self.score_count)
                delta2 = score_q - self.score_mean
                self.score_m2 += delta * delta2

            if self.cal_count >= self.n_welford:
                if self.score_count > 1:
                    var_q = c_div_trunc(self.score_m2, self.score_count - 1)
                    if var_q < 0:
                        var_q = 0
                    # Clamp to INT32_MAX before isqrt32 (matches AVR int32_t)
                    sd_q = isqrt32(min(var_q, INT32_MAX))
                else:
                    sd_q = 0
                adaptive_thr = self.score_mean + self.k_sigma * sd_q
                self.thr_q = max(self.thr_floor_q, adaptive_thr)
                self.consec_anom = 0
                self.state = STATE_MONITORING

            return {
                "score_q": score_q,
                "thr_q": self.thr_q,
                "is_anom": 0,
                "drift": 0,
                "is_calibrating": 1,
                "consec_anom": 0,
                "mean_q8": list(self.mean_q8),
                "x_q_raw": inf["x_q_raw"],
                "y_q_out": inf["y_q_out"],
                "per_channel_sq_err_q": inf["per_channel_sq_err_q"],
                "top_channel_idx": inf["top_channel_idx"],
                "top_channel_name": inf["top_channel_name"],
                "top_channel_share_pct": inf["top_channel_share_pct"],
            }

        # STATE_MONITORING
        x_q_raw = scale_adc_to_xq_raw_q8(
            adc_raw, self.mean_q8, self.inv_scale_q10
        )
        inf = int8_forward_from_xq_raw(
            self.q_model, x_q_raw, channel_names=self.channel_names
        )
        score_q = int(inf["score_q"])
        is_anom = 1 if score_q > self.thr_q else 0
        drift = 0

        if is_anom == 0:
            # Anti-poisoning gate OPEN: absorb smooth circadian drift
            self.consec_anom = 0
            self._update_ewma_channels(adc_raw)
        else:
            # Anti-poisoning gate CLOSED: freeze baseline and count persistence
            self.consec_anom += 1
            if self.consec_anom >= self.k_drift:
                drift = 1
                self.reset_calibration()

        return {
            "score_q": score_q,
            "thr_q": self.thr_q,
            "is_anom": is_anom,
            "drift": drift,
            "is_calibrating": 0,
            "consec_anom": self.consec_anom,
            "mean_q8": list(self.mean_q8),
            "x_q_raw": inf["x_q_raw"],
            "y_q_out": inf["y_q_out"],
            "per_channel_sq_err_q": inf["per_channel_sq_err_q"],
            "top_channel_idx": inf["top_channel_idx"],
            "top_channel_name": inf["top_channel_name"],
            "top_channel_share_pct": inf["top_channel_share_pct"],
        }
