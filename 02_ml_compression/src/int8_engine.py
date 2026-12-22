"""Bit-exact INT8 fixed-point neural network engine, PTQ quantizer, and C header exporter.

Phase 2 core module (pure Python 3.8+ standard library, zero external deps).
Mirrors 1-to-1 the integer/fixed-point arithmetic that will execute on the
FPU-less ATmega328P (Arduino UNO) in Phase 3:
  - Symmetric INT8 weights: w_q in [-127, 127], zero_point = 0
  - Asymmetric/symmetric INT8 activations: x_q in [-128, 127]
  - INT32 accumulators with INT32 quantized biases
  - Fixed-point requantization: M = (S_x * S_w) / S_y ~= M0 * 2^(-shift),
    with M0 in [16384, 32767] (Q15 int16_t) and sign-aware rounding shift
  - Integer ReLU: max(zero_point_out, y_q)
  - Exact integer reconstruction error: sum_c (x_q_raw[c] - y_q[c])^2 in int32_t
"""

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

INT8_MIN = -128
INT8_MAX = 127
INT8_SYM_MAX = 127
INT16_MIN = -32768
INT16_MAX = 32767
INT32_MIN = -2147483648
INT32_MAX = 2147483647


def clamp_int(val: int, lo: int, hi: int) -> int:
    """Clamp an integer strictly to [lo, hi]."""
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def round_half_away_from_zero(val: float) -> int:
    """Deterministic rounding matching C lroundf() behavior."""
    if val >= 0.0:
        return int(math.floor(val + 0.5))
    return -int(math.floor(-val + 0.5))


def quantize_multiplier_q15(real_multiplier: float) -> Tuple[int, int]:
    """Decompose real_multiplier > 0 into (M0, shift) with M0 in [16384, 32767].

    Approximates: real_multiplier ~= M0 * 2^(-shift)
    Relative error is at most 0.5 / 16384 ~= 0.003% (3e-5).
    """
    if real_multiplier <= 0.0:
        raise ValueError(f"real_multiplier must be > 0, got {real_multiplier}")

    # frexp returns (mantissa in [0.5, 1.0), exp) such that real_multiplier = mantissa * 2^exp
    mantissa, exp = math.frexp(real_multiplier)
    m0 = round_half_away_from_zero(mantissa * 32768.0)
    shift = 15 - exp

    if m0 == 32768:
        m0 //= 2
        shift -= 1

    if shift < 0:
        # Rare case where real_multiplier >= 1.0; clamp shift to 0 if needed
        raise ValueError(
            f"Unsupported real_multiplier >= 1.0 ({real_multiplier}); "
            "check layer scale calibration."
        )
    return int(m0), int(shift)


def requantize_fixed_point(acc: int, m0: int, shift: int, zero_point_out: int) -> int:
    """Bit-exact integer requantization matching ATmega328P C implementation.

    Computes round((acc * m0) / 2^shift) + zero_point_out, clamped to [-128, 127].
    """
    prod = int(acc) * int(m0)  # int64_t intermediate in C
    if shift == 0:
        scaled = prod
    else:
        half = 1 << (shift - 1)
        if prod >= 0:
            scaled = (prod + half) >> shift
        else:
            scaled = -(((-prod) + half) >> shift)
    return clamp_int(scaled + int(zero_point_out), INT8_MIN, INT8_MAX)


def fp32_forward_with_activations(
    layers: Sequence[Dict[str, object]],
    x_vec: Sequence[float],
) -> Tuple[List[float], List[List[float]]]:
    """Reference FP32 forward pass returning (output_vec, list_of_layer_outputs)."""
    cur = [float(v) for v in x_vec]
    activations: List[List[float]] = []

    for layer in layers:
        weights = layer["weight"]  # [out_features x in_features]
        bias = layer["bias"]  # [out_features]
        act = layer["activation"]

        nxt: List[float] = []
        for out_idx, w_row in enumerate(weights):
            acc = float(bias[out_idx])
            for in_idx, w_val in enumerate(w_row):
                acc += cur[in_idx] * float(w_val)
            if act == "relu" and acc < 0.0:
                acc = 0.0
            nxt.append(acc)

        activations.append(nxt)
        cur = nxt

    return cur, activations


def _compute_asymmetric_qparams(min_val: float, max_val: float) -> Tuple[float, int]:
    """Compute asymmetric INT8 (scale, zero_point) covering [min_val, max_val] and 0.0."""
    r_min = min(float(min_val), 0.0)
    r_max = max(float(max_val), 0.0)
    if r_max - r_min < 1e-8:
        return 1.0 / 127.0, 0

    scale = (r_max - r_min) / 255.0
    zp = round_half_away_from_zero(-r_min / scale) + INT8_MIN
    zp = clamp_int(zp, INT8_MIN, INT8_MAX)
    return scale, zp


def quantize_model_ptq(
    fp32_model_dict: Dict[str, object],
    Z_calib: Sequence[Sequence[float]],
    io_headroom: float = 1.5,
    hidden_headroom: float = 1.25,
) -> Dict[str, object]:
    """Perform static Post-Training Quantization (PTQ) using strictly normal calibration data.

    Design choices for ATmega328P anomaly detection:
      1. Shared symmetric scale S_io (zero_point = 0) for network input and final output:
         lets the MCU compute squared error (x_q_raw[c] - y_q[c])^2 directly in int32_t
         without any output rescaling or floating-point operations.
      2. Symmetric per-layer INT8 weights (zero_point = 0) to eliminate weight-offset
         overhead inside inner MAC loops.
      3. Asymmetric INT8 activations for ReLU hidden layers (exploiting non-negative range
         [0, max] to gain ~2x resolution over symmetric quantization).
    """
    if not Z_calib:
        raise ValueError("Z_calib must not be empty for PTQ calibration")

    layers = fp32_model_dict["layers"]
    n_layers = len(layers)

    # 1. Calibrate shared symmetric input/output scale S_io on Z_calib (S1-Val normal)
    max_abs_in = max(abs(float(v)) for row in Z_calib for v in row)
    r_io = max(max_abs_in * float(io_headroom), 1e-4)
    s_io = r_io / float(INT8_SYM_MAX)
    zp_io = 0

    # 2. Collect FP32 hidden activation ranges on Z_calib
    act_mins = [float("inf")] * n_layers
    act_maxs = [float("-inf")] * n_layers
    for row in Z_calib:
        _, layer_outs = fp32_forward_with_activations(layers, row)
        for l_idx, vec in enumerate(layer_outs):
            lo = min(vec)
            hi = max(vec)
            if lo < act_mins[l_idx]:
                act_mins[l_idx] = lo
            if hi > act_maxs[l_idx]:
                act_maxs[l_idx] = hi

    # 3. Quantize each layer sequentially
    q_layers: List[Dict[str, object]] = []
    cur_scale = s_io
    cur_zp = zp_io

    for l_idx, layer in enumerate(layers):
        weights = layer["weight"]
        bias = layer["bias"]
        act = str(layer["activation"])
        is_last = l_idx == (n_layers - 1)

        # Symmetric weight quantization per layer
        max_abs_w = max(abs(float(w)) for row in weights for w in row)
        s_w = max(max_abs_w, 1e-8) / float(INT8_SYM_MAX)
        w_q = [
            [
                clamp_int(round_half_away_from_zero(float(w) / s_w), -INT8_SYM_MAX, INT8_SYM_MAX)
                for w in row
            ]
            for row in weights
        ]

        # Output activation scale & zero-point
        if is_last:
            # Share exact symmetric S_io with input for direct integer MSE
            s_out = s_io
            zp_out = zp_io
        else:
            # Hidden ReLU layers are >= 0; apply headroom for mild afternoon drift
            hi_padded = max(act_maxs[l_idx] * float(hidden_headroom), 1e-4)
            lo_padded = min(act_mins[l_idx], 0.0)
            s_out, zp_out = _compute_asymmetric_qparams(lo_padded, hi_padded)

        # Quantize bias to int32 in units of (cur_scale * s_w)
        s_acc = cur_scale * s_w
        b_q = [
            clamp_int(round_half_away_from_zero(float(b) / s_acc), INT32_MIN, INT32_MAX)
            for b in bias
        ]

        # Fixed-point requantization multiplier M = (cur_scale * s_w) / s_out
        real_mult = s_acc / s_out
        m0, shift = quantize_multiplier_q15(real_mult)

        q_layers.append(
            {
                "name": str(layer["name"]),
                "in_features": int(layer["in_features"]),
                "out_features": int(layer["out_features"]),
                "activation": act,
                "weight_q": w_q,
                "bias_q": b_q,
                "weight_scale": s_w,
                "input_scale": cur_scale,
                "input_zero_point": cur_zp,
                "output_scale": s_out,
                "output_zero_point": zp_out,
                "m0": m0,
                "shift": shift,
            }
        )

        cur_scale = s_out
        cur_zp = zp_out

    # Compute exact Flash (PROGMEM) & SRAM footprint for ATmega328P
    total_weights = sum(l["in_features"] * l["out_features"] for l in q_layers)
    total_biases = sum(l["out_features"] for l in q_layers)
    max_width = max(max(l["in_features"], l["out_features"]) for l in q_layers)
    # Flash: int8 weights + int32 biases + 6 bytes metadata per layer + 24 bytes scaler
    flash_bytes = total_weights * 1 + total_biases * 4 + len(q_layers) * 6 + 24
    # SRAM: two ping-pong int8 activation buffers + int16 unclipped input buffer (6*2=12B)
    sram_bytes = 2 * max_width + (q_layers[0]["in_features"] * 2)

    return {
        "dims": list(fp32_model_dict["dims"]),
        "io_scale": s_io,
        "io_zero_point": zp_io,
        "io_headroom": float(io_headroom),
        "hidden_headroom": float(hidden_headroom),
        "n_params": total_weights + total_biases,
        "n_macs": total_weights,
        "flash_bytes_progmem": flash_bytes,
        "sram_bytes_buffers": sram_bytes,
        "layers": q_layers,
    }


def quantize_input_z(z_vec: Sequence[float], io_scale: float) -> Tuple[List[int], List[int]]:
    """Quantize a normalized Z-vector into (x_q_raw_int16, x_q_clamped_int8).

    - x_q_clamped_int8 feeds layer 0 (strictly int8_t in [-128, 127]).
    - x_q_raw_int16 preserves unclipped anomaly magnitude for the final int32_t MSE.
    """
    x_raw: List[int] = []
    x_clamped: List[int] = []
    for v in z_vec:
        q = clamp_int(round_half_away_from_zero(float(v) / io_scale), INT16_MIN, INT16_MAX)
        x_raw.append(q)
        x_clamped.append(clamp_int(q, INT8_MIN, INT8_MAX))
    return x_raw, x_clamped


def int8_forward_and_score(
    q_model: Dict[str, object],
    z_vec: Sequence[float],
) -> Dict[str, object]:
    """Run bit-exact integer forward pass and compute integer anomaly score.

    Returns:
      - x_q_raw: unclipped int16 input in S_io units
      - x_q_in: clamped int8 input fed to layer 0
      - y_q_out: reconstructed int8 output in S_io units
      - per_channel_sq_err_q: list of 6 int32 squared errors (x_q_raw[c] - y_q_out[c])^2
      - score_q: int32 sum of per_channel_sq_err_q (exact integer anomaly score for MCU)
      - mse_approx: float MSE equivalent (score_q * io_scale^2 / C) for comparison with FP32
    """
    s_io = float(q_model["io_scale"])
    x_q_raw, cur = quantize_input_z(z_vec, s_io)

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

            # Verify strict int32_t bounds (catches overflow early during simulation)
            if not (INT32_MIN <= acc <= INT32_MAX):
                raise OverflowError(f"INT32 accumulator overflow in layer {layer['name']}: {acc}")

            y_q = requantize_fixed_point(acc, m0, shift, zp_out)
            if act == "relu" and y_q < zp_out:
                y_q = zp_out
            nxt.append(y_q)

        cur = nxt

    per_ch_sq_err_q: List[int] = []
    score_q = 0
    for x_r, y_r in zip(x_q_raw, cur):
        diff = int(x_r) - int(y_r)
        sq = diff * diff
        per_ch_sq_err_q.append(sq)
        score_q += sq

    if not (INT32_MIN <= score_q <= INT32_MAX):
        raise OverflowError(f"INT32 anomaly score overflow: {score_q}")

    n_channels = len(x_q_raw)
    mse_approx = (float(score_q) * (s_io * s_io)) / float(n_channels)

    return {
        "x_q_raw": x_q_raw,
        "x_q_in": [clamp_int(v, INT8_MIN, INT8_MAX) for v in x_q_raw],
        "y_q_out": cur,
        "per_channel_sq_err_q": per_ch_sq_err_q,
        "score_q": score_q,
        "mse_approx": mse_approx,
    }


def export_c_header(
    q_model: Dict[str, object],
    scaler_dict: Dict[str, object],
    threshold_q: int,
    output_path: Union[str, Path],
    model_label: str = "AE_INT8",
    golden_vectors: Sequence[Dict[str, object]] = (),
) -> Path:
    """Export quantized model parameters and scaler constants as a PROGMEM-ready C header."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dims = q_model["dims"]
    s_io = float(q_model["io_scale"])
    means = [float(v) for v in scaler_dict["means"]]
    eff_stds = [float(v) for v in scaler_dict["effective_stds"]]

    # Precompute fixed-point input scaling: x_q_raw[c] ~= round((adc[c] - mean_q) * inv_scale_q15 >> 15)
    # Using Q15 inverse scale: inv_s[c] = 1 / (eff_std[c] * s_io) -> store Q12 fixed-point int16
    mean_i16 = [round_half_away_from_zero(m) for m in means]
    inv_scale_q10 = [round_half_away_from_zero(1024.0 / (sd * s_io)) for sd in eff_stds]

    lines: List[str] = [
        "/* Auto-generated by edge-anomaly-tinyml Phase 2 (int8_engine.py).",
        f" * Model: {model_label} | Dims: {' -> '.join(str(d) for d in dims)}",
        f" * Params: {q_model['n_params']} | MACs: {q_model['n_macs']} | "
        f"PROGMEM Flash: ~{q_model['flash_bytes_progmem']} B | SRAM buffers: {q_model['sram_bytes_buffers']} B",
        " */",
        "#ifndef AUTOENCODER_INT8_PARAMS_H",
        "#define AUTOENCODER_INT8_PARAMS_H",
        "",
        "#include <stdint.h>",
        "#ifdef __AVR__",
        "#include <avr/pgmspace.h>",
        "#else",
        "#ifndef PROGMEM",
        "#define PROGMEM",
        "#endif",
        "#endif",
        "",
        f"#define AE_INPUT_DIM {dims[0]}",
        f"#define AE_HIDDEN_DIM {dims[1]}",
        f"#define AE_LATENT_DIM {dims[2]}",
        f"#define AE_NUM_LAYERS {len(q_model['layers'])}",
        f"#define AE_IO_SCALE_F {s_io:.8f}f",
        f"#define AE_THRESHOLD_SCORE_Q {int(threshold_q)}L",
        "",
        "// Regularized scaler constants (x_q_raw[c] = ((adc[c] - mean) * inv_scale_q10 + 512) >> 10)",
        f"static const int16_t AE_SCALER_MEAN_I16[AE_INPUT_DIM] PROGMEM = {{{', '.join(str(v) for v in mean_i16)}}};",
        f"static const int16_t AE_SCALER_INV_SCALE_Q10[AE_INPUT_DIM] PROGMEM = {{{', '.join(str(v) for v in inv_scale_q10)}}};",
        "",
    ]

    for idx, layer in enumerate(q_model["layers"]):
        lname = str(layer["name"]).upper()
        flat_w = [w for row in layer["weight_q"] for w in row]
        b_q = layer["bias_q"]
        lines.extend(
            [
                f"// Layer {idx}: {layer['name']} ({layer['in_features']} -> {layer['out_features']}, act={layer['activation']})",
                f"#define AE_L{idx}_IN {layer['in_features']}",
                f"#define AE_L{idx}_OUT {layer['out_features']}",
                f"#define AE_L{idx}_ZP_IN {layer['input_zero_point']}",
                f"#define AE_L{idx}_ZP_OUT {layer['output_zero_point']}",
                f"#define AE_L{idx}_M0 {layer['m0']}",
                f"#define AE_L{idx}_SHIFT {layer['shift']}",
                f"static const int8_t AE_{lname}_W[{len(flat_w)}] PROGMEM = {{{', '.join(str(w) for w in flat_w)}}};",
                f"static const int32_t AE_{lname}_B[{len(b_q)}] PROGMEM = {{{', '.join(f'{b}L' for b in b_q)}}};",
                "",
            ]
        )

    if golden_vectors:
        lines.append("/* Golden parity test vectors (for Phase 3 bare-metal C verification):")
        for g_idx, gv in enumerate(golden_vectors):
            lines.append(
                f" * Vec #{g_idx}: x_q_in={gv['x_q_in']} -> y_q_out={gv['y_q_out']} | score_q={gv['score_q']}"
            )
        lines.append(" */")
        lines.append("")

    lines.append("#endif // AUTOENCODER_INT8_PARAMS_H")
    lines.append("")

    out_file.write_text("\n".join(lines), encoding="utf-8")
    return out_file
