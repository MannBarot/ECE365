// Stick PWM for autonomy: Arduino Uno R3 generating 4 stick signals from PC setpoints.
// Same signal generator as firmware/stick_pwm_test (340 Hz, Timer1, D4-D7, 1k/2k dividers),
// but the PC sends ABSOLUTE offsets from center instead of incremental key nudges,
// and a watchdog centers every stick if the PC goes quiet.
//
// Serial protocol, 115200 baud, one command per line ('\n'):
//   S <dA> <dB> <dC> <dD>   set each channel to center + offset (us). Also the heartbeat.
//                           Offsets are clamped to +/- MAX_OFFSET_US[ch].
//   C                       center all channels
//   ?                       print state
// Replies: "OK ..." after '?', "WATCHDOG centered" when the heartbeat is lost,
//          "ERR ..." for a malformed line.
//
// Channel map (Mode 2, as wired in CONTEXT.md):
//   A = D4 left vertical  (throttle)   B = D5 left horizontal (yaw)
//   C = D6 right vertical (pitch)      D = D7 right horizontal (roll)
//
// Uses Timer1 (pins 9/10 PWM and the Servo library are unavailable). Timer0 (millis) is untouched.

#include <Arduino.h>

// ---- Calibration (TODO: measure every axis before any flight) ----
const uint16_t PERIOD_US = 2941;           // measured 340 Hz
const uint16_t PW_MIN_US = 441;            // TODO: real stick minimum (placeholder ~15%)
const uint16_t PW_MAX_US = 2882;           // TODO: real stick maximum (placeholder ~98%)
// Center = average of min and max: (441 + 2882) / 2 = 1661 us (56.5% duty, ~1.86 V average).
// Same for both axes of both sticks. TODO: per-axis measured rest values.
// Known problem: the earlier 1435 us center made the left stick read TOP center. Not yet
// checked at 1661 us. Confirm throttle (A) rests at its real center before flying.
const uint16_t CENTER_US = (PW_MIN_US + PW_MAX_US) / 2;
uint16_t centerUs[4] = {CENTER_US, CENTER_US, CENTER_US, CENTER_US};  // A, B, C, D

// Largest offset the PC may request per channel. Throttle and yaw are LOCKED at center
// because the model only commands forward and sideways motion. Raise C/D only after testing.
const int MAX_OFFSET_US[4] = {0, 0, 300, 300};

// No valid 'S' line for this long -> all sticks centered (DJI hover in Normal mode).
const unsigned long WATCHDOG_MS = 300;

// ---- Internals (signal generator unchanged from stick_pwm_test) ----
const uint16_t PERIOD_TICKS = PERIOD_US * 2;      // prescaler 8 -> 0.5 us per tick
const uint8_t CH_MASK[4] = {_BV(PD4), _BV(PD5), _BV(PD6), _BV(PD7)};
const uint8_t ALL_MASK = _BV(PD4) | _BV(PD5) | _BV(PD6) | _BV(PD7);

volatile uint16_t evTick[2][4];
volatile uint8_t evMask[2][4];
volatile uint8_t evN[2];
volatile uint8_t active = 0;
volatile bool newData = false;
volatile uint8_t evIdx = 0;

uint16_t pwUs[4];

ISR(TIMER1_COMPA_vect) {
  if (newData) { active ^= 1; newData = false; }
  PORTD |= ALL_MASK;
  evIdx = 0;
  OCR1B = evTick[active][0];
}

ISR(TIMER1_COMPB_vect) {
  uint8_t b = active;
  do {
    PORTD &= ~evMask[b][evIdx];
    evIdx++;
  } while (evIdx < evN[b] && evTick[b][evIdx] <= TCNT1 + 8);
  OCR1B = (evIdx < evN[b]) ? evTick[b][evIdx] : 0xFFFF;
}

void applyPulseWidths() {
  while (newData) {}
  uint8_t w = active ^ 1;

  uint8_t order[4] = {0, 1, 2, 3};
  for (uint8_t i = 1; i < 4; i++) {
    uint8_t k = order[i];
    int8_t j = i - 1;
    while (j >= 0 && pwUs[order[j]] > pwUs[k]) { order[j + 1] = order[j]; j--; }
    order[j + 1] = k;
  }

  uint8_t n = 0;
  for (uint8_t i = 0; i < 4; i++) {
    uint16_t t = pwUs[order[i]] * 2;
    if (n > 0 && evTick[w][n - 1] == t) {
      evMask[w][n - 1] |= CH_MASK[order[i]];
    } else {
      evTick[w][n] = t;
      evMask[w][n] = CH_MASK[order[i]];
      n++;
    }
  }
  evN[w] = n;
  newData = true;
}

void setOffset(uint8_t ch, long offset) {
  offset = constrain(offset, (long)-MAX_OFFSET_US[ch], (long)MAX_OFFSET_US[ch]);
  pwUs[ch] = (uint16_t)constrain((long)centerUs[ch] + offset, (long)PW_MIN_US, (long)PW_MAX_US);
}

void centerAll() {
  for (uint8_t i = 0; i < 4; i++) setOffset(i, 0);
  applyPulseWidths();
}

void printState() {
  Serial.print("OK");
  for (uint8_t i = 0; i < 4; i++) {
    Serial.print(' ');
    Serial.print((char)('A' + i));
    Serial.print('=');
    Serial.print(pwUs[i]);
  }
  Serial.println();
}

unsigned long lastHeartbeatMs = 0;
bool watchdogTripped = true;  // start centered until the PC talks to us

char line[48];
uint8_t lineLen = 0;

void handleLine() {
  line[lineLen] = '\0';
  char cmd = toupper(line[0]);
  if (cmd == 'S') {
    long d[4];
    char *p = line + 1;
    for (uint8_t i = 0; i < 4; i++) {
      char *end;
      d[i] = strtol(p, &end, 10);
      if (end == p) { Serial.println("ERR bad S line"); return; }
      p = end;
    }
    for (uint8_t i = 0; i < 4; i++) setOffset(i, d[i]);
    applyPulseWidths();
    lastHeartbeatMs = millis();
    watchdogTripped = false;
  } else if (cmd == 'C') {
    centerAll();
  } else if (cmd == '?') {
    printState();
  } else if (lineLen > 0) {
    Serial.println("ERR unknown command");
  }
}

void setup() {
  for (uint8_t i = 0; i < 4; i++) setOffset(i, 0);
  applyPulseWidths();
  active ^= 1; newData = false;
  applyPulseWidths();
  active ^= 1; newData = false;

  DDRD |= ALL_MASK;
  PORTD &= ~ALL_MASK;

  noInterrupts();
  TCCR1A = 0;
  TCCR1B = _BV(WGM12) | _BV(CS11);
  OCR1A = PERIOD_TICKS - 1;
  OCR1B = 0xFFFF;
  TCNT1 = 0;
  TIMSK1 = _BV(OCIE1A) | _BV(OCIE1B);
  interrupts();

  Serial.begin(115200);
  Serial.println("Ready autonomy v1. S dA dB dC dD | C | ?");
  printState();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) handleLine();
      lineLen = 0;
    } else if (lineLen < sizeof(line) - 1) {
      line[lineLen++] = c;
    } else {
      lineLen = 0;  // overlong line: drop it
      Serial.println("ERR line too long");
    }
  }
  if (!watchdogTripped && millis() - lastHeartbeatMs > WATCHDOG_MS) {
    centerAll();
    watchdogTripped = true;
    Serial.println("WATCHDOG centered");
  }
}
