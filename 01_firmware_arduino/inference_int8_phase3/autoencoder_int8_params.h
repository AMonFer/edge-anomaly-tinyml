/*
 * Phase 3 — Quantized INT8 Autoencoder Parameters & Golden Vectors (PROGMEM)
 *
 * Model: AE_SMALL_QAT_INT8 (EXP-010) | Architecture: 6 -> 16 -> 3 -> 16 -> 6
 * Params: 329 | MACs: 288 | PROGMEM Flash (model): ~500 B | Inference SRAM: 44 B
 *
 * All read-only arrays are placed in Flash memory via PROGMEM so they occupy
 * 0 bytes of ATmega328P SRAM. Use AE_READ_I8 / AE_READ_I16 / AE_READ_I32 to
 * access elements portably on both AVR and desktop C/C++ toolchains.
 */

#ifndef AUTOENCODER_INT8_PARAMS_H
#define AUTOENCODER_INT8_PARAMS_H

#include <stdint.h>

#ifdef __AVR__
#include <avr/pgmspace.h>
#define AE_READ_I8(addr)  ((int8_t)pgm_read_byte(addr))
#define AE_READ_I16(addr) ((int16_t)pgm_read_word(addr))
#define AE_READ_I32(addr) ((int32_t)pgm_read_dword(addr))
#else
#ifndef PROGMEM
#define PROGMEM
#endif
#define AE_READ_I8(addr)  (*(addr))
#define AE_READ_I16(addr) (*(addr))
#define AE_READ_I32(addr) (*(addr))
#endif

#define AE_INPUT_DIM 6
#define AE_HIDDEN_DIM 16
#define AE_LATENT_DIM 3
#define AE_NUM_LAYERS 4
#define AE_STATIC_THRESHOLD_SCORE_Q 76L
#define AE_NUM_GOLDEN 5

// Regularized Q10 inverse scale factors:
// x_q_raw[c] = round((((adc[c] << 8) - mean_q8[c]) * inv_scale_q10[c]) / 2^18)
static const int16_t AE_SCALER_INV_SCALE_Q10[AE_INPUT_DIM] PROGMEM = {
  2257, 2257, 750, 1487, 1506, 2257
};

// S1-Train morning reference channel means in Q8 fixed-point (mean * 256).
// Used for bit-exact golden self-test verification from raw 10-bit ADC inputs.
static const int32_t AE_SCALER_MEAN_Q8_INIT[AE_INPUT_DIM] PROGMEM = {
  77635L, 198970L, 185674L, 159308L, 149732L, 102498L
};

// Layer 0: enc1 (6 -> 16, activation = ReLU)
#define AE_L0_IN 6
#define AE_L0_OUT 16
#define AE_L0_ZP_IN 0
#define AE_L0_ZP_OUT -128
#define AE_L0_M0 22182
#define AE_L0_SHIFT 21
static const int8_t AE_ENC1_W[96] PROGMEM = {
  8, 93, 2, 83, 13, 0, -5, 44, 59, 12, 72, 2, -2, 67, 53, 52, 77, 1,
  -20, 40, -35, -27, -96, 9, -14, -42, -74, -59, -38, -2, -18, -5, 49, 71, 45, 5,
  -21, 107, 48, 28, -20, 5, -22, -3, 41, -9, -14, 0, -2, -70, -80, -49, -77, -3,
  3, -10, -24, -2, 10, -3, -5, -30, -9, -30, -25, 0, 10, -78, 14, -47, 20, -7,
  -2, 1, -24, -35, -51, 1, -9, 76, -127, 27, -7, -2, -27, 109, 46, -25, -107, 9,
  -22, 14, 63, -37, -123, 10
};
static const int32_t AE_ENC1_B[16] PROGMEM = {
  1714L, -443L, -529L, -1257L, -647L, 544L, 136L, -47L,
  729L, -210L, -909L, -527L, -1202L, 3412L, 2453L, 603L
};

// Layer 1: enc2 (16 -> 3, activation = ReLU)
#define AE_L1_IN 16
#define AE_L1_OUT 3
#define AE_L1_ZP_IN -128
#define AE_L1_ZP_OUT -128
#define AE_L1_M0 23237
#define AE_L1_SHIFT 22
static const int8_t AE_ENC2_W[48] PROGMEM = {
  27, -22, -12, 39, 33, -33, 7, -8, 34, 27, 12, -35, 12, 127, 8, -23,
  74, 39, 72, 59, -40, 50, 57, 1, -31, -8, -15, -61, 14, 75, 74, 59,
  7, -5, -1, 56, 57, -31, 39, 33, 38, 8, 39, -1, 52, -42, 98, 99
};
static const int32_t AE_ENC2_B[3] PROGMEM = {
  1740L, 777L, 1135L
};

// Layer 2: dec1 (3 -> 16, activation = ReLU)
#define AE_L2_IN 3
#define AE_L2_OUT 16
#define AE_L2_ZP_IN -128
#define AE_L2_ZP_OUT -128
#define AE_L2_M0 18082
#define AE_L2_SHIFT 21
static const int8_t AE_DEC1_W[48] PROGMEM = {
  -81, 64, 6, -6, 74, -21, 0, 0, 0, 0, 0, 0,
  9, -87, 60, 56, -12, 81, 0, 0, 0, 33, 65, -8,
  0, 0, 0, 9, 6, 97, 81, -88, 4, -6, 26, -121,
  0, 0, 0, 127, 37, -5, -38, 12, -63, -58, 86, 34
};
static const int32_t AE_DEC1_B[16] PROGMEM = {
  1307L, -2505L, 0L, 0L, 2343L, 1256L, 0L, -128L,
  0L, -1106L, 812L, 581L, 0L, -2138L, 3560L, 2504L
};

// Layer 3: dec2 (16 -> 6, activation = linear)
#define AE_L3_IN 16
#define AE_L3_OUT 6
#define AE_L3_ZP_IN -128
#define AE_L3_ZP_OUT 0
#define AE_L3_M0 23263
#define AE_L3_SHIFT 23
static const int8_t AE_DEC2_W[96] PROGMEM = {
  -16, 26, 0, 0, 12, 11, 0, 9, 0, -22, -13, 12, 0, -7, 14, -20,
  -20, 69, 0, 0, -77, -52, 0, 46, 0, -15, -69, -48, 0, 72, -87, 62,
  50, 15, 0, 0, -14, -15, 0, -6, 0, -13, -51, -89, 0, -127, 33, 105,
  57, 43, 0, 0, -67, -63, 0, 32, 0, -47, -7, 47, 0, 25, 11, 28,
  37, 43, 0, 0, 3, -73, 0, 26, 0, -99, 44, 85, 0, -5, 103, 23,
  -9, -37, 0, 0, 9, -14, 0, 26, 0, 9, 19, -3, 0, -9, -2, 20
};
static const int32_t AE_DEC2_B[6] PROGMEM = {
  779L, -2328L, 1024L, -687L, 349L, -912L
};

// 5 real physical golden parity vectors from Phase 2 (golden_vectors.json):
//   Vec #0: S1_val_normal          -> score_q = 9
//   Vec #1: S3_afternoon_normal    -> score_q = 3166
//   Vec #2: S3_ep1_depressive      -> score_q = 170167
//   Vec #3: S3_ep2_hyperactive     -> score_q = 509363
//   Vec #4: S2_domain_shift_normal -> score_q = 458450
static const int16_t AE_GOLDEN_ADC_RAW[AE_NUM_GOLDEN][AE_INPUT_DIM] PROGMEM = {
  {304, 772, 732, 614, 582, 401},
  {307, 725, 670, 535, 522, 402},
  {308, 605, 453, 424, 406, 403},
  {307, 976, 982, 925, 935, 402},
  {304, 760, 720, 598, 571, 708}
};

static const int32_t AE_GOLDEN_SCORE_Q[AE_NUM_GOLDEN] PROGMEM = {
  9L, 3166L, 170167L, 509363L, 458450L
};

#endif // AUTOENCODER_INT8_PARAMS_H
