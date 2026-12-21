# Experiment & Metrics Log

Chronological log of modeling, INT8 quantization, and bare-metal deployment experiments.

| ID | Phase | Date | Model / Config | AUPRC | FPR/day | RAM (bytes) | Flash (bytes) | Latency (ms) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EXP-001a | Phase 2 | 2026-12-21 | IsolationForest (default SSL: `n=200, ms=256, mf=1.0`, `thr=q99.5`) | `S3: 0.3135` / `S2: 0.6674` | `S3: 580.4` / `S2: 411.4` | N/A (PC/Colab) | N/A | N/A | `EpRecall: 9/9 (S3), 5/5 (S2)`. Scale-invariance of trees isolates `S3` normal afternoon drift (`temp=308`, `pot=402`). Unsupervised S1-Val grid pick (`ms=64, mf=1.0`): `S3=0.2848`. |
| EXP-001b | Phase 2 | 2026-12-21 | IsolationForest (Oracle ceiling over 30-config grid: `n=300, ms=1.0, mf=0.5, bs=True`) | `S3: 0.6015` / `S2: 0.5013` | `S3: 362.7` | N/A (PC/Colab) | N/A | N/A | Upper bound of IsolationForest on 6ch (`EpRecall: 9/9`). Causal 4-LDR diagnostic (`S3=0.5490`) confirms tree axis-cut & scale-invariance bottleneck. |