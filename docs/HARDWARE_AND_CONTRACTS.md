# Hardware Inventory & Data Contracts

## 1. Confirmed Inventory ($0 Budget)
- **Microcontroller:** 1x Arduino UNO (ATmega328P — 2 KB SRAM, 32 KB Flash, 1 KB EEPROM, 16 MHz, no FPU) + USB cable.
- **Prototyping:** 1x Breadboard + ~20 jumper wires.
- **Temperature:** Internal ATmega328P silicon temperature sensor (ADC channel 8 via `ADMUX`, `1.1 V` internal reference — 0 wires, \$0). *(Note: the 2x `52AB LM35 DZ` units from the kit were experimentally verified as counterfeit NPN transistors via `~0.67 V` Base-Emitter junction drop with `+Vs` disconnected and removed from active wiring).*
- **Light:** 6x 2-pin LDR photoresistors (non-polarized; require external `10 kΩ` voltage-divider resistors).
- **Resistors (±5% tolerance, 4-band):**
  - `10 kΩ` (Brown-Black-Orange-Gold) — assigned to LDR voltage dividers.
  - `220 Ω` (Red-Red-Brown-Gold) — assigned to LED current limiting.
  - `1 kΩ` (Brown-Black-Red-Gold) — spare / optional LED dimming.
  - `4.7 kΩ` (Yellow-Violet-Red-Gold) — spare / alternative LDR divider for high-sunlight tuning.
- **Control / Simulation:** 1x `B10K` 10 kΩ linear potentiometer, 3x Pushbuttons (use Arduino `INPUT_PULLUP` to save external resistors and jumpers).
- **Indicators:** LEDs in Red, Yellow, Green, Blue, and White.

## 2. Pinout Map (Confirmed Baseline)
- `ADC8` (internal): ATmega328P internal silicon temperature sensor (`temp_mcu_raw`, 0 external pins/wires)
- `A0`–`A3`: 4x LDR photoresistors (`light1_raw`–`light4_raw`, each paired with a `10 kΩ` resistor in a voltage divider; oriented in distinct angles/zones to capture circadian rhythm and depressive/hyperactive anomalies)
- `A5`: `B10K` Potentiometer (`pot_raw` — physical domain-shift injector)
- `D2`–`D4`: 3x Pushbuttons using internal `INPUT_PULLUP` (Active-LOW: `D2` = Ground-truth anomaly label in software-debounced **toggle** mode for Phase 1; `D3` = Force recalibration — Phase 3; `D4` = Simulate network outage — Phase 4)
- `D8`: Green LED + `220 Ω` resistor (Normal operation / `btn_anomaly = 0`)
- `D9`: Yellow LED + `220 Ω` resistor (Calibrating baseline — Phase 3)
- `D10`: Red LED + `220 Ω` resistor (Anomaly detected / `btn_anomaly = 1`)
- `D11`: Blue LED + `220 Ω` resistor (Offline / SQLite buffer active — Phase 4)

> **Phase 1 Jumper Budget Note:** Phase 1 wires `A0`–`A3` (4x LDRs) + `A5` (`B10K` pot) + `D2` pushbutton + `D8` (Green) and `D10` (Red) LEDs (~13–15 jumpers total, comfortably within the ~20 jumpers available). `D3`, `D4`, `D9`, and `D11` remain reserved for Phases 3–4.

## 3. Data Contract — Phase 1 (Serial -> CSV)
- **Baud rate:** `9600` (finalize at Phase 1 kickoff if higher speed is needed).
- **Target sampling rate:** 1 sample every 5 seconds.
- **Arduino Serial Line (8 raw integer fields):**
  `timestamp_ms,temp_mcu_raw,light1_raw,light2_raw,light3_raw,light4_raw,pot_raw,btn_anomaly`
  - Boot/diagnostic lines emitted by Arduino start with `#` and are ignored by the Python logger.
- **Python Logger CSV Header (9 fields, flushed per row):**
  `host_ts,timestamp_ms,temp_mcu_raw,light1_raw,light2_raw,light3_raw,light4_raw,pot_raw,btn_anomaly`
  - `host_ts`: Local ISO-8601 timestamp added by the Python host logger so day/night cycles remain anchored to wall-clock time even if `millis()` resets.

## 4. Data Contract — Phase 4 (Edge Alert -> Gateway)
The Arduino does not stream raw continuous readings; it only emits compact event payloads or periodic summaries:
`ts,score,thr,is_anom,drift` (compact CSV or minimal JSON format to preserve SRAM).