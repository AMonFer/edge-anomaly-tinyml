"""Unit tests for Phase 1 serial_logger (no hardware required)."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import serial_logger  # noqa: E402


class TestParseArduinoLine(unittest.TestCase):
    def test_valid_normal_row(self):
        line = "5000,342,610,590,625,580,512,0\r\n"
        self.assertEqual(
            serial_logger.parse_arduino_line(line),
            (5000, 342, 610, 590, 625, 580, 512, 0),
        )

    def test_valid_anomaly_row_at_adc_bounds(self):
        line = "0,0,1023,0,1023,512,1023,1"
        self.assertEqual(
            serial_logger.parse_arduino_line(line),
            (0, 0, 1023, 0, 1023, 512, 1023, 1),
        )

    def test_ignores_empty_comments_and_header(self):
        self.assertIsNone(serial_logger.parse_arduino_line(""))
        self.assertIsNone(serial_logger.parse_arduino_line("   \r\n"))
        self.assertIsNone(
            serial_logger.parse_arduino_line("# READY phase1_logger interval_ms=5000")
        )
        self.assertIsNone(
            serial_logger.parse_arduino_line("# EVENT anomaly_toggle=1 ts=12345")
        )
        self.assertIsNone(
            serial_logger.parse_arduino_line(
                "timestamp_ms,temp_mcu_raw,light1_raw,light2_raw,light3_raw,light4_raw,pot_raw,btn_anomaly"
            )
        )

    def test_rejects_wrong_column_count(self):
        with self.assertRaises(ValueError):
            serial_logger.parse_arduino_line("5000,342,610,590")

    def test_rejects_non_integer_garbage(self):
        with self.assertRaises(ValueError):
            serial_logger.parse_arduino_line("5000,342,abc,590,625,580,512,0")

    def test_rejects_negative_timestamp(self):
        with self.assertRaises(ValueError):
            serial_logger.parse_arduino_line("-1,342,610,590,625,580,512,0")

    def test_rejects_adc_out_of_range(self):
        with self.assertRaises(ValueError):
            serial_logger.parse_arduino_line("5000,342,1024,590,625,580,512,0")
        with self.assertRaises(ValueError):
            serial_logger.parse_arduino_line("5000,-5,610,590,625,580,512,0")

    def test_rejects_invalid_anomaly_flag(self):
        with self.assertRaises(ValueError):
            serial_logger.parse_arduino_line("5000,342,610,590,625,580,512,2")


class TestLogStreamToCsv(unittest.TestCase):
    def test_writes_header_and_filters_boot_noise(self):
        fake_stream = [
            b"\xff\xfeGARBAGE_BOOT_BYTES\r\n",
            b"# READY phase1_logger interval_ms=5000\r\n",
            b"timestamp_ms,temp_mcu_raw,light1_raw,light2_raw,light3_raw,light4_raw,pot_raw,btn_anomaly\r\n",
            b"5000,345,610,600,595,620,510,0\r\n",
            b"10000,346,612,605\r\n",  # truncated line -> dropped
            b"# EVENT anomaly_toggle=1 ts=12000\r\n",
            b"15000,348,180,190,175,200,890,1\r\n",
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "smoke_test.csv"
            summary = serial_logger.log_stream_to_csv(
                fake_stream, output_path=out_csv, quiet=True
            )

            self.assertEqual(summary["rows_written"], 2)
            self.assertEqual(summary["anomaly_rows"], 1)
            self.assertEqual(summary["dropped_lines"], 2)

            with out_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))

            self.assertEqual(len(rows), 3)
            self.assertEqual(tuple(rows[0]), serial_logger.CSV_HEADER)
            # First data row: host_ts + 8 raw fields
            self.assertEqual(len(rows[1]), 9)
            self.assertIn("T", rows[1][0])  # ISO-8601 date-time separator
            self.assertEqual(rows[1][1:], ["5000", "345", "610", "600", "595", "620", "510", "0"])
            self.assertEqual(rows[2][1:], ["15000", "348", "180", "190", "175", "200", "890", "1"])

    def test_respects_max_samples_limit(self):
        fake_stream = [
            b"1000,340,500,500,500,500,500,0\r\n",
            b"6000,341,501,501,501,501,501,0\r\n",
            b"11000,342,502,502,502,502,502,1\r\n",
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "limited.csv"
            summary = serial_logger.log_stream_to_csv(
                fake_stream, output_path=out_csv, max_samples=2, quiet=True
            )
            self.assertEqual(summary["rows_written"], 2)
            self.assertEqual(summary["anomaly_rows"], 0)


if __name__ == "__main__":
    unittest.main()
