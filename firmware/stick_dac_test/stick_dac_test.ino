// Stick DAC bench test: Arduino Uno R3 + MCP4728.
// Type commands into the Serial Monitor (115200 baud, line ending "Newline") to set stick voltages.
//
//   A 1.80   set channel A to 1.80 V   (channels A, B, C, D)
//   C        set all channels to their center voltage
//   ?        print the current voltages
//
// Every output is clamped to [VMIN, VMAX], the range measured on the real sticks.
// Requires the "Adafruit MCP4728" library (install it with the Arduino Library Manager).

#include <Wire.h>
#include <Adafruit_MCP4728.h>

Adafruit_MCP4728 dac;

const float VMIN = 0.50;    // measured stick minimum
const float VMAX = 3.22;    // measured stick maximum
const float VREF = 4.096;   // internal 2.048 V reference x2 gain

// TODO: replace these with each axis's measured rest/center voltage.
float centerV[4] = {1.86, 1.86, 1.86, 1.86};
float currentV[4];

const MCP4728_channel_t CH[4] = {
  MCP4728_CHANNEL_A, MCP4728_CHANNEL_B, MCP4728_CHANNEL_C, MCP4728_CHANNEL_D
};

void setVoltage(int i, float v) {
  v = constrain(v, VMIN, VMAX);
  uint16_t code = (uint16_t)(v / VREF * 4095.0 + 0.5);
  dac.setChannelValue(CH[i], code, MCP4728_VREF_INTERNAL, MCP4728_GAIN_2X);
  currentV[i] = v;
}

void centerAll() {
  for (int i = 0; i < 4; i++) setVoltage(i, centerV[i]);
}

void printState() {
  for (int i = 0; i < 4; i++) {
    Serial.print((char)('A' + i));
    Serial.print('=');
    Serial.print(currentV[i], 3);
    Serial.print(i < 3 ? "  " : "\n");
  }
}

void setup() {
  Serial.begin(115200);
  if (!dac.begin()) {
    Serial.println("MCP4728 not found - check SDA/SCL/power wiring");
    while (true) {}
  }
  centerAll();
  Serial.println("Ready. Commands: 'A 1.80', 'C', '?'");
  printState();
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  line.toUpperCase();
  if (line.length() == 0) return;

  char cmd = line.charAt(0);
  if (cmd == 'C' && line.length() == 1) {
    centerAll();
  } else if (cmd == '?') {
    // print only
  } else if (cmd >= 'A' && cmd <= 'D' && line.length() > 2) {
    setVoltage(cmd - 'A', line.substring(2).toFloat());
  } else {
    Serial.println("Unknown command");
    return;
  }
  printState();
}
