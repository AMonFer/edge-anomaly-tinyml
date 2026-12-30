/*
 * Phase 3 — O(1) Hybrid Online Statistical Calibration (Zero Float, Fixed-Point Q8)
 *
 * 1-to-1 C translation of `HybridOnlineCalibratorO1` in
 * `02_ml_compression/src/online_calibration.py` (EXP-012 verified):
 *   1. CALIBRATING (N = 20 samples = 100 s):
 *        - O(1) Welford running means in Q8 (`mean_q8[6]`).
 *        - O(1) Welford mean/variance on post-warmup `score_q` (skipping first 4).
 *        - Sets `thr_q = max(THR_FLOOR_Q, score_mean + 6 * isqrt32(var))`.
 *   2. MONITORING:
 *        - Anti-poisoning gate: updates `mean_q8` via sign-aware bit-shift EWMA
 *          (`>> 4`, alpha = 1/16) strictly when `is_anom == 0`.
 *        - Persistent drift detector: freezes baseline when `is_anom == 1`; if
 *          `consec_anom >= 30` (150 s), emits `drift = 1` and restarts Welford.
 *
 * Exact runtime SRAM footprint: 47 bytes (`struct OnlineCalibO1`).
 */

#ifndef ONLINE_CALIB_O1_H
#define ONLINE_CALIB_O1_H

#include <stdint.h>
#include "tinyml_int8_infer.h"

#define OCAL_STATE_CALIBRATING 0U
#define OCAL_STATE_MONITORING  1U

// Empirically validated EXP-012 defaults (5 s sampling period)
#define OCAL_N_WELFORD    20U
#define OCAL_WARMUP_SKIP  4U
#define OCAL_EWMA_SHIFT   4U
#define OCAL_K_SIGMA      6L
#define OCAL_THR_FLOOR_Q  3000L
#define OCAL_K_DRIFT      30U

struct OnlineCalibO1 {
  int32_t  mean_q8[AE_INPUT_DIM]; // 24 B
  int32_t  score_mean;            //  4 B
  int64_t  score_m2;              //  8 B
  int32_t  thr_q;                 //  4 B
  uint16_t cal_count;             //  2 B
  uint16_t score_count;           //  2 B
  uint16_t consec_anom;           //  2 B
  uint8_t  state;                 //  1 B  (Total: 47 B)
};

struct OnlineCalibStepOut {
  int32_t score_q;
  int32_t thr_q;
  uint8_t is_anom;
  uint8_t drift;
  uint8_t is_calibrating;
  uint8_t just_finished_cal;
  uint8_t top_channel_idx;
  uint8_t top_channel_share_pct;
};

// Deterministic bit-shift integer square root: returns floor(sqrt(val)).
static inline int32_t ocal_isqrt32(int32_t val) {
  if (val <= 0L) {
    return 0L;
  }
  uint32_t n = (uint32_t)val;
  uint32_t res = 0UL;
  uint32_t bit = 1UL << 30;

  while (bit > n) {
    bit >>= 2;
  }

  while (bit != 0UL) {
    if (n >= (res + bit)) {
      n -= (res + bit);
      res = (res >> 1) + bit;
    } else {
      res >>= 1;
    }
    bit >>= 2;
  }

  return (int32_t)res;
}

static inline void ocal_reset_calibration(OnlineCalibO1* cal) {
  for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
    cal->mean_q8[c] = 0L;
  }
  cal->score_mean = 0L;
  cal->score_m2 = 0LL;
  cal->cal_count = 0U;
  cal->score_count = 0U;
  cal->consec_anom = 0U;
  cal->state = OCAL_STATE_CALIBRATING;
}

static inline void ocal_init(OnlineCalibO1* cal) {
  cal->thr_q = OCAL_THR_FLOOR_Q;
  ocal_reset_calibration(cal);
}

static inline void ocal_update_welford_channels(
    OnlineCalibO1* cal,
    const int16_t adc_raw[AE_INPUT_DIM]) {
  int32_t denom = (int32_t)cal->cal_count;
  for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
    int32_t x_q8 = ((int32_t)adc_raw[c]) << 8;
    int32_t delta_q8 = x_q8 - cal->mean_q8[c];
    cal->mean_q8[c] += (delta_q8 / denom);
  }
}

static inline void ocal_update_ewma_channels(
    OnlineCalibO1* cal,
    const int16_t adc_raw[AE_INPUT_DIM]) {
  for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
    int32_t diff_q8 = (((int32_t)adc_raw[c]) << 8) - cal->mean_q8[c];
    int32_t step_val;
    if (diff_q8 >= 0L) {
      step_val = diff_q8 >> OCAL_EWMA_SHIFT;
    } else {
      step_val = -((-diff_q8) >> OCAL_EWMA_SHIFT);
    }
    cal->mean_q8[c] += step_val;
  }
}

static inline void ocal_step(
    OnlineCalibO1* cal,
    const int16_t adc_raw[AE_INPUT_DIM],
    OnlineCalibStepOut* out) {
  TinyMlInferResult inf;
  out->just_finished_cal = 0U;

  if (cal->state == OCAL_STATE_CALIBRATING) {
    cal->cal_count++;
    ocal_update_welford_channels(cal, adc_raw);
    ae_infer_from_adc_q8(adc_raw, cal->mean_q8, &inf);

    if (cal->cal_count > OCAL_WARMUP_SKIP) {
      cal->score_count++;
      int32_t delta = inf.score_q - cal->score_mean;
      cal->score_mean += (delta / (int32_t)cal->score_count);
      int32_t delta2 = inf.score_q - cal->score_mean;
      cal->score_m2 += (int64_t)delta * (int64_t)delta2;
    }

    if (cal->cal_count >= OCAL_N_WELFORD) {
      int32_t sd_q = 0L;
      if (cal->score_count > 1U) {
        int64_t var_q = cal->score_m2 / (int64_t)(cal->score_count - 1U);
        if (var_q < 0LL) {
          var_q = 0LL;
        }
        if (var_q > 2147483647LL) {
          var_q = 2147483647LL;
        }
        sd_q = ocal_isqrt32((int32_t)var_q);
      }

      int32_t adaptive_thr = cal->score_mean + (OCAL_K_SIGMA * sd_q);
      cal->thr_q = (adaptive_thr > OCAL_THR_FLOOR_Q) ? adaptive_thr : OCAL_THR_FLOOR_Q;
      cal->consec_anom = 0U;
      cal->state = OCAL_STATE_MONITORING;
      out->just_finished_cal = 1U;
    }

    out->score_q = inf.score_q;
    out->thr_q = cal->thr_q;
    out->is_anom = 0U;
    out->drift = 0U;
    out->is_calibrating = 1U;
    out->top_channel_idx = inf.top_channel_idx;
    out->top_channel_share_pct = inf.top_channel_share_pct;
    return;
  }

  // OCAL_STATE_MONITORING
  ae_infer_from_adc_q8(adc_raw, cal->mean_q8, &inf);
  uint8_t is_anom = (inf.score_q > cal->thr_q) ? 1U : 0U;
  uint8_t drift = 0U;

  if (is_anom == 0U) {
    // Anti-poisoning gate OPEN: absorb smooth circadian drift
    cal->consec_anom = 0U;
    ocal_update_ewma_channels(cal, adc_raw);
  } else {
    // Anti-poisoning gate CLOSED: freeze baseline and count persistence
    cal->consec_anom++;
    if (cal->consec_anom >= OCAL_K_DRIFT) {
      drift = 1U;
      ocal_reset_calibration(cal);
    }
  }

  out->score_q = inf.score_q;
  out->thr_q = cal->thr_q;
  out->is_anom = is_anom;
  out->drift = drift;
  out->is_calibrating = 0U;
  out->top_channel_idx = inf.top_channel_idx;
  out->top_channel_share_pct = inf.top_channel_share_pct;
}

#endif // ONLINE_CALIB_O1_H
