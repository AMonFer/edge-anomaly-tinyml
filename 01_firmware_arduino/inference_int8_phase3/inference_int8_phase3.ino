/*
 * Phase 3 — Bare-Metal INT8 Anomaly Detection & O(1) Online Calibration
 *
 * Target Hardware: Arduino UNO (ATmega328P, 2 KB SRAM, 32 KB Flash, 16 MHz, no FPU)
 *   - ADC8 (internal): ATmega328P silicon temperature sensor (1.1 V ref)
 *   - A0..A3         : 4x LDR photoresistors + 10 kOhm voltage dividers to GND
 *   - A5             : B10K linear potentiometer (physical domain-shift injector)
 *   - D3             : Pushbutton (INPUT_PULLUP, Active-LOW -> force recalibration)
 *   - D8             : Green LED  + 220 Ohm resistor (Normal monitoring)
 *   - D9             : Yellow LED + 220 Ohm resistor (Welford calibration active)
 *   - D10            : Red LED    + 220 Ohm resistor (Anomaly detected)
 *
 * Serial Contract (9600 baud, Phase 4 compatible):
 *   - Data frame every 5000 ms: ts,score,thr,is_anom,drift
 *   - Diagnostic/event lines start with '#' (ignored by telemetry parsers)
 *   - Interactive 1-letter commands:
 *       'T' -> Run 5/5 golden vector self-test + micros() latency benchmark
 *       'C' -> Force O(1) Welford recalibration (same as pressing D3)
 *       'V' -> Toggle verbose debug output (# RAW adc/mean/latency)
 */

#include <Arduino.h>
#include "autoencoder_int8_params.h"
#include "tinyml_int8_infer.h"
#include "online_calib_o1.h"

// Pinout map (aligned with docs/HARDWARE_AND_CONTRACTS.md)
const uint8_t PIN_LIGHT1     = A0;
const uint8_t PIN_LIGHT2     = A1;
const uint8_t PIN_LIGHT3     = A2;
const uint8_t PIN_LIGHT4     = A3;
const uint8_t PIN_POT        = A5;

const uint8_t PIN_BTN_RECAL  = 3;
const uint8_t PIN_LED_GREEN  = 8;
const uint8_t PIN_LED_YELLOW = 9;
const uint8_t PIN_LED_RED    = 10;

const unsigned long SAMPLE_INTERVAL_MS = 5000UL;
const unsigned long DEBOUNCE_DELAY_MS  = 50UL;

// Global O(1) calibrator state (47 bytes SRAM)
OnlineCalibO1 g_cal;

// Button debounce & runtime flags
unsigned long g_lastSampleMs   = 0UL;
unsigned long g_lastDebounceMs = 0UL;
int  g_lastBtnReading          = HIGH;
int  g_stableBtnState          = HIGH;
bool g_verboseMode             = false;

void printChannelName(uint8_t idx) {
  switch (idx) {
    case 0U: Serial.print(F("temp_mcu_raw")); break;
    case 1U: Serial.print(F("light1_raw"));   break;
    case 2U: Serial.print(F("light2_raw"));   break;
    case 3U: Serial.print(F("light3_raw"));   break;
    case 4U: Serial.print(F("light4_raw"));   break;
    case 5U: Serial.print(F("pot_raw"));      break;
    default: Serial.print(F("unknown"));      break;
  }
}

void updateStatusLeds(uint8_t isCalibrating, uint8_t isAnom) {
  if (isCalibrating != 0U) {
    digitalWrite(PIN_LED_GREEN,  LOW);
    digitalWrite(PIN_LED_YELLOW, HIGH);
    digitalWrite(PIN_LED_RED,    LOW);
  } else if (isAnom != 0U) {
    digitalWrite(PIN_LED_GREEN,  LOW);
    digitalWrite(PIN_LED_YELLOW, LOW);
    digitalWrite(PIN_LED_RED,    HIGH);
  } else {
    digitalWrite(PIN_LED_GREEN,  HIGH);
    digitalWrite(PIN_LED_YELLOW, LOW);
    digitalWrite(PIN_LED_RED,    LOW);
  }
}

// Read external analog pin cleanly on the shared ATmega328P ADC multiplexer.
int16_t readAnalogStable(uint8_t pin) {
  (void)analogRead(pin);      // Dummy read to settle Sample & Hold capacitor
  delayMicroseconds(100);
  long sum = 0L;
  for (uint8_t i = 0U; i < 16U; i++) {
    sum += analogRead(pin);
    delayMicroseconds(1250);  // 16 * 1250 us = 20 ms
  }
  return (int16_t)(sum >> 4); // Pure integer divide by 16
}

// Read ATmega328P internal silicon temperature sensor (ADC8, 1.1 V ref) and
// restore AVcc (5 V) reference afterwards so external A0..A5 reads stay accurate.
int16_t readInternalTempRaw() {
  ADMUX = (_BV(REFS1) | _BV(REFS0) | _BV(MUX3));
  ADCSRA |= _BV(ADEN);

  // Let AREF decoupling capacitor settle from 5.0 V down to 1.1 V
  delay(15);

  // Discard first conversion after reference change (ATmega328P datasheet §24.5.2)
  ADCSRA |= _BV(ADSC);
  while (bit_is_set(ADCSRA, ADSC)) { /* wait */ }
  (void)ADCW;

  long sum = 0L;
  for (uint8_t i = 0U; i < 8U; i++) {
    ADCSRA |= _BV(ADSC);
    while (bit_is_set(ADCSRA, ADSC)) { /* wait */ }
    sum += ADCW;
    delayMicroseconds(500);
  }

  // Restore default AVcc (5 V) reference for external sensors
  ADMUX = _BV(REFS0);
  delay(10);
  (void)analogRead(PIN_LIGHT1); // Flush old reference charge

  return (int16_t)(sum >> 3);   // Pure integer divide by 8
}

// Run bit-exact 5/5 golden vector verification and measure real micros() latency.
void runGoldenSelfTest() {
  int32_t init_mean_q8[AE_INPUT_DIM];
  for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
    init_mean_q8[c] = AE_READ_I32(&AE_SCALER_MEAN_Q8_INIT[c]);
  }

  uint8_t passed = 0U;
  unsigned long totalLatUs = 0UL;

  for (uint8_t g = 0U; g < AE_NUM_GOLDEN; g++) {
    int16_t adc_vec[AE_INPUT_DIM];
    for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
      adc_vec[c] = AE_READ_I16(&AE_GOLDEN_ADC_RAW[g][c]);
    }
    int32_t expected_score = AE_READ_I32(&AE_GOLDEN_SCORE_Q[g]);

    TinyMlInferResult res;
    unsigned long t0 = micros();
    ae_infer_from_adc_q8(adc_vec, init_mean_q8, &res);
    unsigned long dt = micros() - t0;
    totalLatUs += dt;

    if (res.score_q == expected_score) {
      passed++;
    } else {
      Serial.print(F("# GOLDEN MISMATCH vec="));
      Serial.print(g);
      Serial.print(F(" got="));
      Serial.print(res.score_q);
      Serial.print(F(" exp="));
      Serial.println(expected_score);
    }
  }

  unsigned long avgLatUs = totalLatUs / (unsigned long)AE_NUM_GOLDEN;
  if (passed == AE_NUM_GOLDEN) {
    Serial.print(F("# GOLDEN PASS "));
  } else {
    Serial.print(F("# GOLDEN FAIL "));
  }
  Serial.print(passed);
  Serial.print('/');
  Serial.print(AE_NUM_GOLDEN);
  Serial.print(F(" avg_lat_us="));
  Serial.println(avgLatUs);
}

void triggerManualRecalibration(const __FlashStringHelper* sourceTag, unsigned long now) {
  ocal_reset_calibration(&g_cal);
  updateStatusLeds(1U, 0U);
  Serial.print(F("# EVENT recalibrate_manual source="));
  Serial.print(sourceTag);
  Serial.print(F(" ts="));
  Serial.println(now);
}

// Non-blocking software debounce for D3 (Active-LOW recalibration trigger)
void pollRecalButton(unsigned long now) {
  int reading = digitalRead(PIN_BTN_RECAL);

  if (reading != g_lastBtnReading) {
    g_lastDebounceMs = now;
    g_lastBtnReading = reading;
  }

  if ((now - g_lastDebounceMs) >= DEBOUNCE_DELAY_MS) {
    if (reading != g_stableBtnState) {
      g_stableBtnState = reading;
      if (g_stableBtnState == LOW) {
        triggerManualRecalibration(F("btn_D3"), now);
      }
    }
  }
}

// Non-blocking 1-letter Serial command parser ('T', 'C', 'V')
void pollSerialCommands(unsigned long now) {
  while (Serial.available() > 0) {
    char cmd = (char)Serial.read();
    if (cmd == '\r' || cmd == '\n' || cmd == ' ') {
      continue;
    }

    if (cmd == 'T' || cmd == 't') {
      runGoldenSelfTest();
    } else if (cmd == 'C' || cmd == 'c') {
      triggerManualRecalibration(F("serial_C"), now);
    } else if (cmd == 'V' || cmd == 'v') {
      g_verboseMode = !g_verboseMode;
      Serial.print(F("# VERBOSE mode="));
      Serial.println(g_verboseMode ? F("ON") : F("OFF"));
    } else {
      Serial.print(F("# WARN unknown_cmd="));
      Serial.println(cmd);
    }
  }
}

void setup() {
  pinMode(PIN_BTN_RECAL,  INPUT_PULLUP);
  pinMode(PIN_LED_GREEN,  OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_RED,    OUTPUT);

  ocal_init(&g_cal);
  updateStatusLeds(1U, 0U);

  Serial.begin(9600);
  delay(200);

  Serial.println(F("# READY phase3_tinyml_int8 model=AE_SMALL_QAT_INT8 interval_ms=5000"));
  runGoldenSelfTest();
  Serial.println(F("# CMDS T=golden_test C=recalibrate V=toggle_verbose"));
  Serial.print(F("# STATE CALIBRATING n_welford="));
  Serial.println(OCAL_N_WELFORD);
  Serial.println(F("ts,score,thr,is_anom,drift"));

  // Emit first sample shortly after boot instead of waiting a full 5 s
  g_lastSampleMs = millis() - SAMPLE_INTERVAL_MS;
}

void loop() {
  unsigned long now = millis();

  pollRecalButton(now);
  pollSerialCommands(now);

  if ((now - g_lastSampleMs) >= SAMPLE_INTERVAL_MS) {
    g_lastSampleMs = now;

    // Acquire all 6 sensor channels (internal silicon temp first, then AVcc pins)
    int16_t adcRaw[AE_INPUT_DIM];
    adcRaw[0] = readInternalTempRaw();
    adcRaw[1] = readAnalogStable(PIN_LIGHT1);
    adcRaw[2] = readAnalogStable(PIN_LIGHT2);
    adcRaw[3] = readAnalogStable(PIN_LIGHT3);
    adcRaw[4] = readAnalogStable(PIN_LIGHT4);
    adcRaw[5] = readAnalogStable(PIN_POT);

    OnlineCalibStepOut stepOut;
    unsigned long t0 = micros();
    ocal_step(&g_cal, adcRaw, &stepOut);
    unsigned long latUs = micros() - t0;

    // Update physical LEDs reflecting active state after this step
    updateStatusLeds((g_cal.state == OCAL_STATE_CALIBRATING) ? 1U : 0U, stepOut.is_anom);

    // Official 5-column telemetry contract (Phase 4 compatible)
    Serial.print(now);
    Serial.print(',');
    Serial.print(stepOut.score_q);
    Serial.print(',');
    Serial.print(stepOut.thr_q);
    Serial.print(',');
    Serial.print(stepOut.is_anom);
    Serial.print(',');
    Serial.println(stepOut.drift);

    // On-device integer XAI when an anomaly is active
    if (stepOut.is_anom != 0U) {
      Serial.print(F("# XAI top="));
      printChannelName(stepOut.top_channel_idx);
      Serial.print(F(" share="));
      Serial.print(stepOut.top_channel_share_pct);
      Serial.println('%');
    }

    // Lifecycle & drift diagnostic events
    if (stepOut.drift != 0U) {
      Serial.println(F("# EVENT drift_detected=1 action=auto_recalibrate"));
    }
    if (stepOut.just_finished_cal != 0U) {
      Serial.print(F("# STATE MONITORING thr="));
      Serial.println(stepOut.thr_q);
    }

    // Optional verbose telemetry ('V')
    if (g_verboseMode) {
      Serial.print(F("# RAW adc=["));
      for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
        if (c > 0U) {
          Serial.print(',');
        }
        Serial.print(adcRaw[c]);
      }
      Serial.print(F("] mean=["));
      for (uint8_t c = 0U; c < AE_INPUT_DIM; c++) {
        if (c > 0U) {
          Serial.print(',');
        }
        Serial.print(g_cal.mean_q8[c] >> 8);
      }
      Serial.print(F("] state="));
      Serial.print((g_cal.state == OCAL_STATE_CALIBRATING) ? F("CAL") : F("MON"));
      Serial.print(F(" lat_us="));
      Serial.println(latUs);
    }
  }
}
