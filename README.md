# Bare-Metal Edge AI & Offline-First Anomaly Detection

An end-to-end system for self-supervised multivariate time-series anomaly detection under extreme memory constraints (<2 KB SRAM) and intermittent connectivity, cross-validated on public biotelemetry data.

## Architecture & Phases

| Phase | Directory | Objective |
| :--- | :--- | :--- |
| **1. Data Acquisition** | `01_firmware_arduino/logger_phase1/` | Multivariate breadboard circuit (LM35 + light + potentiometer + pushbuttons) and serial logger with manual anomaly labeling. |
| **2. Modeling & Quantization** | `02_ml_compression/` | Self-supervised modeling (FP32 vs. INT8), Pareto frontier analysis (AUPRC, FPR/day), and C header weight export. |
| **3. Bare-Metal Inference** | `01_firmware_arduino/inference_int8_phase3/` | Pure C/C++ INT8 inference on Arduino UNO (`PROGMEM`, no FPU) + online statistical calibration against domain shift. |
| **4. Offline-First Pipeline** | `03_edge_cloud_pipeline/` | Compact edge alert ingestion, local SQLite outage buffer, batch sync to PostgreSQL, and monitoring dashboard. |
| **5. Scientific Benchmark** | `04_bovine_benchmark/` | Replication of the SSL + INT8 compression pipeline on an open public bovine biotelemetry dataset. |

## Technical Documentation
- [Hardware Inventory & Data Contracts](docs/HARDWARE_AND_CONTRACTS.md)
- [Experiment & Metrics Log](docs/EXPERIMENT_LOG.md)