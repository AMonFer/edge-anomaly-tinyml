"""Phase 1 Serial-to-CSV Data Logger for Arduino UNO.

Reads 8-field raw integer CSV rows from the Arduino over USB Serial at 9600 baud.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

ARDUINO_COLUMNS = (
    "timestamp_ms",
    "temp_mcu_raw",
    "light1_raw",
    "light2_raw",
    "light3_raw",
    "light4_raw",
    "pot_raw",
    "btn_anomaly",
)
CSV_HEADER = ("host_ts",) + ARDUINO_COLUMNS
ARDUINO_HEADER_LINE = ",".join(ARDUINO_COLUMNS)

ADC_MIN = 0
ADC_MAX = 1023


def parse_arduino_line(raw_line: str) -> Optional[Tuple[int, ...]]:
    """Parse and validate a single line received from Arduino Serial.

    Returns:
        - `None` if the line is empty, a `#` diagnostic comment, or the Arduino CSV header.
        - A tuple of 8 validated integers `(timestamp_ms, temp_mcu_raw, light1_raw,
          light2_raw, light3_raw, light4_raw, pot_raw, btn_anomaly)` if valid.

    Raises:
        ValueError: If the line looks like a data row but is malformed or out of range.
    """
    line = raw_line.strip()
    if not line or line.startswith("#") or line == ARDUINO_HEADER_LINE:
        return None

    parts = line.split(",")
    if len(parts) != len(ARDUINO_COLUMNS):
        raise ValueError(
            "Expected {} fields, got {}: {!r}".format(
                len(ARDUINO_COLUMNS), len(parts), line
            )
        )

    try:
        values = tuple(int(p.strip()) for p in parts)
    except ValueError as exc:
        raise ValueError("Non-integer field in line: {!r}".format(line)) from exc

    timestamp_ms = values[0]
    adc_channels = values[1:7]
    btn_anomaly = values[7]

    if timestamp_ms < 0:
        raise ValueError("Negative timestamp_ms: {}".format(timestamp_ms))

    for idx, adc_val in enumerate(adc_channels, start=1):
        if not (ADC_MIN <= adc_val <= ADC_MAX):
            raise ValueError(
                "Channel {} out of ADC range [0, 1023]: {}".format(
                    ARDUINO_COLUMNS[idx], adc_val
                )
            )

    if btn_anomaly not in (0, 1):
        raise ValueError("Invalid btn_anomaly (expected 0 or 1): {}".format(btn_anomaly))

    return values


def current_host_iso_ts() -> str:
    """Return local ISO-8601 timestamp with timezone offset (seconds precision)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_default_output_path(sample: bool = False, repo_root: Optional[Path] = None) -> Path:
    """Construct timestamped CSV output path inside data/sample or data/raw."""
    if repo_root is None:
        # serial_logger.py lives in <repo>/02_ml_compression/src/serial_logger.py
        repo_root = Path(__file__).resolve().parents[2]
    subdir = "sample" if sample else "raw"
    prefix = "smoke" if sample else "session"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return repo_root / "02_ml_compression" / "data" / subdir / "{}_{}.csv".format(prefix, stamp)


def log_stream_to_csv(
    line_iterable: Iterable[bytes],
    output_path: Path,
    max_samples: Optional[int] = None,
    quiet: bool = False,
) -> Dict[str, object]:
    """Consume raw byte lines from a serial-like stream and write validated CSV rows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists_and_nonempty = output_path.exists() and output_path.stat().st_size > 0

    rows_written = 0
    anomaly_rows = 0
    dropped_lines = 0
    start_monotonic = time.monotonic()

    with output_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists_and_nonempty:
            writer.writerow(CSV_HEADER)
            csv_file.flush()

        for raw_bytes in line_iterable:
            if not raw_bytes:
                continue
            decoded = raw_bytes.decode("utf-8", errors="replace")
            stripped = decoded.strip()

            if stripped.startswith("#") and not quiet:
                print("[ARDUINO] {}".format(stripped))
                continue

            try:
                parsed = parse_arduino_line(decoded)
            except ValueError as err:
                dropped_lines += 1
                if not quiet:
                    print("[WARN] Dropped malformed line ({}): {}".format(dropped_lines, err))
                continue

            if parsed is None:
                continue

            host_ts = current_host_iso_ts()
            row: List[object] = [host_ts] + list(parsed)
            writer.writerow(row)
            csv_file.flush()

            rows_written += 1
            if parsed[7] == 1:
                anomaly_rows += 1

            if not quiet:
                tag = " [ANOM]" if parsed[7] == 1 else ""
                print(
                    "[{:04d}] {} | ms={} mcu={} L=[{},{},{},{}] pot={} anom={}{}".format(
                        rows_written,
                        host_ts,
                        parsed[0],
                        parsed[1],
                        parsed[2],
                        parsed[3],
                        parsed[4],
                        parsed[5],
                        parsed[6],
                        parsed[7],
                        tag,
                    )
                )

            if max_samples is not None and rows_written >= max_samples:
                break

    elapsed_s = time.monotonic() - start_monotonic
    return {
        "output_path": str(output_path),
        "rows_written": rows_written,
        "anomaly_rows": anomaly_rows,
        "dropped_lines": dropped_lines,
        "elapsed_s": round(elapsed_s, 2),
    }


def list_serial_ports() -> int:
    """Print available COM / serial ports using pyserial."""
    try:
        from serial.tools import list_ports
    except ImportError:
        print("Error: pyserial is not installed. Run pip install -r 02_ml_compression/requirements-phase1.txt")
        return 1

    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports detected.")
        return 0

    for port in ports:
        print("{} - {} [{}]".format(port.device, port.description, port.hwid))
    return 0


def _serial_line_generator(ser) -> Iterable[bytes]:
    """Yield lines from an open pyserial.Serial instance until interrupted."""
    while True:
        line = ser.readline()
        if line:
            yield line


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1 Arduino UNO Serial-to-CSV logger (9600 baud -> CSV with host_ts)."
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="List detected serial ports and exit.",
    )
    parser.add_argument(
        "--port",
        type=str,
        help="Serial port name (e.g. COM3).",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=9600,
        help="Serial baud rate (default: 9600).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Save output into 02_ml_compression/data/sample/ instead of data/raw/.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Explicit output CSV path (overrides --sample default naming).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional maximum number of valid rows to capture before exiting cleanly.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_ports:
        return list_serial_ports()

    if not args.port:
        parser.error("--port is required unless --list-ports is specified (e.g. --port COM3).")

    try:
        import serial
    except ImportError:
        print("Error: pyserial is not installed. Activate .venv or install requirements-phase1.txt.")
        return 1

    output_path = args.out if args.out is not None else build_default_output_path(sample=args.sample)

    print("Opening {} at {} baud...".format(args.port, args.baud))
    print("Logging to: {}".format(output_path))
    print("Press Ctrl+C to stop cleanly.\n")

    summary: Optional[Dict[str, object]] = None
    try:
        with serial.Serial(args.port, args.baud, timeout=2.0) as ser:
            # Wait briefly for Arduino UNO auto-reset on serial open and clear boot garbage
            time.sleep(2.0)
            ser.reset_input_buffer()
            summary = log_stream_to_csv(
                _serial_line_generator(ser),
                output_path=output_path,
                max_samples=args.max_samples,
            )
    except KeyboardInterrupt:
        print("\nCapture stopped by user (Ctrl+C).")
    except serial.SerialException as exc:
        print("\nSerial error on {}: {}".format(args.port, exc))
        print("Tip: Make sure Arduino IDE Serial Monitor is CLOSED before running serial_logger.py.")
        return 1

    if summary is not None:
        print(
            "\nSummary -> file={} | rows={} | anomalies={} | dropped={} | elapsed={}s".format(
                summary["output_path"],
                summary["rows_written"],
                summary["anomaly_rows"],
                summary["dropped_lines"],
                summary["elapsed_s"],
            )
        )
    else:
        # Count rows written before KeyboardInterrupt cleanly
        rows_saved = 0
        if output_path.exists():
            with output_path.open("r", encoding="utf-8") as handle:
                rows_saved = max(0, sum(1 for _ in handle) - 1)
        print("Saved {} rows to {}".format(rows_saved, output_path))

    return 0


if __name__ == "__main__":
    sys.exit(main())
