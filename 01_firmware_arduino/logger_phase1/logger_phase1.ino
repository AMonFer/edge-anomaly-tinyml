/*
 * Phase 1 — Multivariate Serial Data Logger
 *
 * Hardware:
 *   - ADC8 (internal): ATmega328P silicon temperature sensor
 *   - A0..A3         : 4x LDR photoresistors + 10 kOhm voltage dividers to GND
 *   - A5             : B10K linear potentiometer
 *   - D2             : Tactile pushbutton
 *   - D8             : Green LED + 220 Ohm resistor (Normal state: btn_anomaly = 0)
 *   - D10            : Red LED   + 220 Ohm resistor (Anomaly state: btn_anomaly = 1)
 *
 * Serial Output:
 *   timestamp_ms,temp_mcu_raw,light1_raw,light2_raw,light3_raw,light4_raw,pot_raw,btn_anomaly
 */

#include <Arduino.h>

const uint8_t PIN_LIGHT1      = A0;
const uint8_t PIN_LIGHT2      = A1;
const uint8_t PIN_LIGHT3      = A2;
const uint8_t PIN_LIGHT4      = A3;
const uint8_t PIN_POT         = A5;

const uint8_t PIN_BTN_ANOMALY = 2;
const uint8_t PIN_LED_GREEN   = 8;
const uint8_t PIN_LED_RED     = 10;

const unsigned long SAMPLE_INTERVAL_MS = 5000UL;  // 1 sample every 5 seconds
const unsigned long DEBOUNCE_DELAY_MS  = 50UL;    // 50 ms button debounce window

unsigned long lastSampleMs    = 0;
unsigned long lastDebounceMs  = 0;
int lastBtnReading            = HIGH;
int stableBtnState            = HIGH;
bool anomalyActive            = false;

void updateStatusLeds() {
  digitalWrite(PIN_LED_GREEN, anomalyActive ? LOW : HIGH);
  digitalWrite(PIN_LED_RED,   anomalyActive ? HIGH : LOW);
}

// Read external analog pin cleanly on the shared ATmega328P ADC multiplexer.
int readAnalogStable(uint8_t pin) {
  (void)analogRead(pin);      // Dummy read to settle internal Sample & Hold capacitor
  delayMicroseconds(100);
  long sum = 0;
  for (uint8_t i = 0; i < 16; i++) {
    sum += analogRead(pin);
    delayMicroseconds(1250);  // 16 * 1250 us = 20 ms
  }
  return (int)(sum >> 4);     // Pure integer divide by 16
}

// Read ATmega328P internal silicon temperature sensor.
// Restores AVcc (5V) reference afterwards so external A0..A5 reads remain accurate.
int readInternalTempRaw() {
  // Select internal 1.1V reference (REFS1=1, REFS0=1) and ADC8 channel (MUX3=1)
  ADMUX = (_BV(REFS1) | _BV(REFS0) | _BV(MUX3));
  ADCSRA |= _BV(ADEN);

  // Let AREF external decoupling cap settle from 5.0V down to 1.1V
  delay(15);

  // Discard first conversion after reference change (ATmega328P datasheet §24.5.2)
  ADCSRA |= _BV(ADSC);
  while (bit_is_set(ADCSRA, ADSC)) { /* wait */ }
  (void)ADCW;

  long sum = 0;
  for (uint8_t i = 0; i < 8; i++) {
    ADCSRA |= _BV(ADSC);
    while (bit_is_set(ADCSRA, ADSC)) { /* wait */ }
    sum += ADCW;
    delayMicroseconds(500);
  }

  // Restore default AVcc (5V) reference for external sensors
  ADMUX = _BV(REFS0);
  delay(10);
  (void)analogRead(PIN_LIGHT1);  // Dummy read to flush old reference charge

  return (int)(sum >> 3);        // Pure integer divide by 8
}

// Non-blocking software debounce for D2 (Active-LOW toggle)
void pollAnomalyButton(unsigned long now) {
  int reading = digitalRead(PIN_BTN_ANOMALY);

  if (reading != lastBtnReading) {
    lastDebounceMs = now;
    lastBtnReading = reading;
  }

  if ((now - lastDebounceMs) >= DEBOUNCE_DELAY_MS) {
    if (reading != stableBtnState) {
      stableBtnState = reading;
      // Trigger toggle on button press (HIGH -> LOW transition)
      if (stableBtnState == LOW) {
        anomalyActive = !anomalyActive;
        updateStatusLeds();
        Serial.print(F("# EVENT anomaly_toggle="));
        Serial.print(anomalyActive ? 1 : 0);
        Serial.print(F(" ts="));
        Serial.println(now);
      }
    }
  }
}

void setup() {
  pinMode(PIN_BTN_ANOMALY, INPUT_PULLUP);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);

  anomalyActive = false;
  updateStatusLeds();

  Serial.begin(9600);
  // Brief pause after power-up so USB-serial link stabilizes
  delay(200);

  Serial.println(F("# READY phase1_logger interval_ms=5000"));
  Serial.println(F("timestamp_ms,temp_mcu_raw,light1_raw,light2_raw,light3_raw,light4_raw,pot_raw,btn_anomaly"));

  // Allow first sample to emit shortly after boot rather than waiting a full 5s
  lastSampleMs = millis() - SAMPLE_INTERVAL_MS;
}

void loop() {
  unsigned long now = millis();

  // Poll button continuously for instant toggle response
  pollAnomalyButton(now);

  if ((now - lastSampleMs) >= SAMPLE_INTERVAL_MS) {
    lastSampleMs = now;

    // Read internal MCU temp first, then external AVcc channels
    int tempMcuRaw = readInternalTempRaw();
    int light1Raw  = readAnalogStable(PIN_LIGHT1);
    int light2Raw  = readAnalogStable(PIN_LIGHT2);
    int light3Raw  = readAnalogStable(PIN_LIGHT3);
    int light4Raw  = readAnalogStable(PIN_LIGHT4);
    int potRaw     = readAnalogStable(PIN_POT);
    uint8_t anom   = anomalyActive ? 1 : 0;

    Serial.print(now);
    Serial.print(',');
    Serial.print(tempMcuRaw);
    Serial.print(',');
    Serial.print(light1Raw);
    Serial.print(',');
    Serial.print(light2Raw);
    Serial.print(',');
    Serial.print(light3Raw);
    Serial.print(',');
    Serial.print(light4Raw);
    Serial.print(',');
    Serial.print(potRaw);
    Serial.print(',');
    Serial.println(anom);
  }
}
