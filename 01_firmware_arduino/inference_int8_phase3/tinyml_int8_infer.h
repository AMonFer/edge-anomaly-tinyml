/*
 * Phase 3 — Bare-Metal Zero-Float INT8 Autoencoder Inference & Integer XAI
 *
 * Pure integer/fixed-point arithmetic mirroring 1-to-1 `int8_engine.py` and
 * `online_calibration.py`:
 *   - Reads weights, biases, and Q10 scales directly from Flash (PROGMEM).
 *   - Uses two 16-byte ping-pong activation buffers + 12-byte unclipped int16
 *     input buffer (44 bytes total inference SRAM).
 *   - Q15 fixed-point requantization with sign-aware rounding shift.
 *   - Integer per-channel squared error attribution (on-device XAI).
 */

#ifndef TINYML_INT8_INFER_H
#define TINYML_INT8_INFER_H

#include <stdint.h>
#include "autoencoder_int8_params.h"

struct TinyMlInferResult {
  int32_t score_q;
  int8_t  y_q_out[AE_INPUT_DIM];
  uint8_t top_channel_idx;
  uint8_t top_channel_share_pct;
};

static inline int8_t ae_clamp_i8(int32_t val) {
  if (val < -128L) {
    return (int8_t)-128;
  }
  if (val > 127L) {
    return (int8_t)127;
  }
  return (int8_t)val;
}

static inline int16_t ae_clamp_i16(int32_t val) {
  if (val < -32768L) {
    return (int16_t)-32768;
  }
  if (val > 32767L) {
    return (int16_t)32767;
  }
  return (int16_t)val;
}

// Bit-exact Q15 requantization: round((acc * m0) / 2^shift) + zp_out, clamped to int8.
static inline int8_t ae_requantize_q15(
    int32_t acc,
    int16_t m0,
    uint8_t shift,
    int8_t zp_out) {
  int64_t prod = (int64_t)acc * (int64_t)m0;
  int64_t scaled;

  if (shift == 0U) {
    scaled = prod;
  } else {
    int64_t half = ((int64_t)1) << (shift - 1U);
    if (prod >= 0LL) {
      scaled = (prod + half) >> shift;
    } else {
      scaled = -(((-prod) + half) >> shift);
    }
  }

  return ae_clamp_i8((int32_t)scaled + (int32_t)zp_out);
}

// Scale 10-bit raw ADC channels into unclipped int16 x_q_raw using Q8 online means
// and PROGMEM Q10 inverse scale factors. Fits strictly in 32-bit int32_t math.
static inline void ae_scale_adc_q8(
    const int16_t adc_raw[AE_INPUT_DIM],
    const int32_t mean_q8[AE_INPUT_DIM],
    int16_t x_q_raw[AE_INPUT_DIM]) {
  for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
    int32_t diff_q8 = (((int32_t)adc_raw[c]) << 8) - mean_q8[c];
    int16_t inv_q10 = AE_READ_I16(&AE_SCALER_INV_SCALE_Q10[c]);
    int32_t prod = diff_q8 * (int32_t)inv_q10;
    int32_t q;

    if (prod >= 0L) {
      q = (prod + 131072L) >> 18;
    } else {
      q = -(((-prod) + 131072L) >> 18);
    }
    x_q_raw[c] = ae_clamp_i16(q);
  }
}

// Generic dense INT8 layer reading weights and biases directly from PROGMEM.
static inline void ae_dense_layer_progmem(
    const int8_t* x_in,
    int8_t* y_out,
    uint8_t in_dim,
    uint8_t out_dim,
    int8_t zp_in,
    int8_t zp_out,
    int16_t m0,
    uint8_t shift,
    uint8_t apply_relu,
    const int8_t* w_progmem,
    const int32_t* b_progmem) {
  for (uint8_t o = 0U; o < out_dim; o++) {
    int32_t acc = AE_READ_I32(&b_progmem[o]);
    const int8_t* w_row = w_progmem + ((uint16_t)o * (uint16_t)in_dim);

    for (uint8_t i = 0U; i < in_dim; i++) {
      int16_t x_centered = (int16_t)x_in[i] - (int16_t)zp_in;
      int8_t w_val = AE_READ_I8(&w_row[i]);
      acc += (int32_t)x_centered * (int32_t)w_val;
    }

    int8_t y_q = ae_requantize_q15(acc, m0, shift, zp_out);
    if (apply_relu && (y_q < zp_out)) {
      y_q = zp_out;
    }
    y_out[o] = y_q;
  }
}

// Full 4-layer forward pass + exact int32 squared reconstruction error + integer XAI.
static inline void ae_infer_from_xq_raw(
    const int16_t x_q_raw[AE_INPUT_DIM],
    TinyMlInferResult* out_res) {
  // 32 bytes ping-pong activation buffers (plus 12 B x_q_raw = 44 B inference SRAM)
  int8_t buf_a[AE_HIDDEN_DIM];
  int8_t buf_b[AE_HIDDEN_DIM];

  for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
    buf_a[c] = ae_clamp_i8((int32_t)x_q_raw[c]);
  }

  // Layer 0: enc1 (6 -> 16, ReLU)
  ae_dense_layer_progmem(
      buf_a, buf_b,
      AE_L0_IN, AE_L0_OUT,
      AE_L0_ZP_IN, AE_L0_ZP_OUT,
      AE_L0_M0, AE_L0_SHIFT,
      1U, AE_ENC1_W, AE_ENC1_B);

  // Layer 1: enc2 (16 -> 3, ReLU)
  ae_dense_layer_progmem(
      buf_b, buf_a,
      AE_L1_IN, AE_L1_OUT,
      AE_L1_ZP_IN, AE_L1_ZP_OUT,
      AE_L1_M0, AE_L1_SHIFT,
      1U, AE_ENC2_W, AE_ENC2_B);

  // Layer 2: dec1 (3 -> 16, ReLU)
  ae_dense_layer_progmem(
      buf_a, buf_b,
      AE_L2_IN, AE_L2_OUT,
      AE_L2_ZP_IN, AE_L2_ZP_OUT,
      AE_L2_M0, AE_L2_SHIFT,
      1U, AE_DEC1_W, AE_DEC1_B);

  // Layer 3: dec2 (16 -> 6, linear)
  ae_dense_layer_progmem(
      buf_b, buf_a,
      AE_L3_IN, AE_L3_OUT,
      AE_L3_ZP_IN, AE_L3_ZP_OUT,
      AE_L3_M0, AE_L3_SHIFT,
      0U, AE_DEC2_W, AE_DEC2_B);

  // Exact integer reconstruction error & single-pass integer XAI attribution
  int32_t score_q = 0L;
  int32_t top_err = -1L;
  uint8_t top_idx = 0U;

  for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
    out_res->y_q_out[c] = buf_a[c];
    int32_t diff = (int32_t)x_q_raw[c] - (int32_t)buf_a[c];
    int32_t sq = diff * diff;
    score_q += sq;
    if (sq > top_err) {
      top_err = sq;
      top_idx = c;
    }
  }

  out_res->score_q = score_q;
  out_res->top_channel_idx = top_idx;

  if (score_q > 0L && top_err > 0L) {
    int32_t pct = (top_err * 100L) / score_q;
    if (pct > 100L) {
      pct = 100L;
    }
    out_res->top_channel_share_pct = (uint8_t)pct;
  } else {
    out_res->top_channel_share_pct = 0U;
  }
}

// Convenience wrapper: scale raw 10-bit ADC using Q8 means and run full inference.
static inline void ae_infer_from_adc_q8(
    const int16_t adc_raw[AE_INPUT_DIM],
    const int32_t mean_q8[AE_INPUT_DIM],
    TinyMlInferResult* out_res) {
  int16_t x_q_raw[AE_INPUT_DIM];
  ae_scale_adc_q8(adc_raw, mean_q8, x_q_raw);
  ae_infer_from_xq_raw(x_q_raw, out_res);
}

#endif // TINYML_INT8_INFER_H
