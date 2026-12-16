//Starter test

const uint8_t PIN_TEMP1 = A0;
const uint8_t PIN_LIGHT1 = A2;
const uint8_t PIN_LED_GREEN = 8;

const unsigned long SAMPLE_INTERVAL_MS = 1000UL; 

unsigned long lastSampleMs = 0;
bool ledState = false;

// Averages 16 samples over 20 ms
// using pure integer math (>> 4) to suppress breadboard AC hum without floats.
int readAnalogStable(uint8_t pin) {
  (void)analogRead(pin);      // Dummy read lets the internal S&H capacitor settle
  delayMicroseconds(100);
  long sum = 0;
  for (uint8_t i = 0; i < 16; i++) {
    sum += analogRead(pin);
    delayMicroseconds(1250);  // 16 * 1250 us = 20 ms window
  }
  return (int)(sum >> 4);     // Integer divide by 16 (no float math needed)
}

void setup() {
  pinMode(PIN_LED_GREEN, OUTPUT);
  digitalWrite(PIN_LED_GREEN, LOW);

  Serial.begin(9600);
  Serial.println(F("# READY starter_test interval_ms=1000"));
  Serial.println(F("timestamp_ms,temp1_raw,light1_raw"));
}

void loop() {
  unsigned long now = millis();
  if (now - lastSampleMs >= SAMPLE_INTERVAL_MS) {
    lastSampleMs = now;

    // Read analog sensors BEFORE toggling the LED to avoid breadboard GND bounce
    int temp1Raw = readAnalogStable(PIN_TEMP1);
    int light1Raw = readAnalogStable(PIN_LIGHT1);

    // Toggle Green LED as a visual heartbeat every sample
    ledState = !ledState;
    digitalWrite(PIN_LED_GREEN, ledState ? HIGH : LOW);

    Serial.print(now);
    Serial.print(',');
    Serial.print(temp1Raw);
    Serial.print(',');
    Serial.println(light1Raw);
  }
}
