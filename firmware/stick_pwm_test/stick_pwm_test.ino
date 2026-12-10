// Stick PWM bench test: Arduino Uno R3 generating 4 stick signals.
// Recreates the measured stick signal: ~340 Hz PWM, 0 to 3.3 V, duty = HIGH time.
//
// Outputs (each goes through a 1k / 2k voltage divider down to 3.3 V, see CONTEXT.md):
//   D4 = channel A, D5 = B, D6 = C, D7 = D
//
// Control: single-key commands over serial at 115200 baud (see loop()).
// Use tools/keyboard_control.py for live keypresses; in the Serial Monitor, type keys and press Enter.
//
// Uses Timer1 (pins 9/10 PWM and the Servo library are unavailable). Timer0 (millis) is untouched.

#include <Arduino.h>

// ---- Measured / calibration values (update these after measuring each axis) ----
const uint16_t PERIOD_US = 2941;           // measured 340 Hz
const uint16_t DEFAULT_MIN_US = 441;       // TODO: measure the real stick minimum (placeholder ~15%)
const uint16_t DEFAULT_MAX_US = 2882;      // TODO: measure the real stick maximum (placeholder ~98%)
uint16_t PW_MIN_US = DEFAULT_MIN_US;
uint16_t PW_MAX_US = DEFAULT_MAX_US;
// Center = average of min and max: (441 + 2882) / 2 = 1661 us (56.5% duty, ~1.86 V average).
// Same for both axes of both sticks. TODO: replace with each axis's measured rest value.
const uint16_t CENTER_US = (DEFAULT_MIN_US + DEFAULT_MAX_US) / 2;
uint16_t centerUs[4] = {CENTER_US, CENTER_US, CENTER_US, CENTER_US};  // A, B, C, D

// ---- Internals ----
const uint16_t PERIOD_TICKS = PERIOD_US * 2;      // prescaler 8 -> 0.5 us per tick
const uint8_t CH_MASK[4] = {_BV(PD4), _BV(PD5), _BV(PD6), _BV(PD7)};
const uint8_t ALL_MASK = _BV(PD4) | _BV(PD5) | _BV(PD6) | _BV(PD7);

// Double-buffered list of falling edges, sorted by time.
volatile uint16_t evTick[2][4];
volatile uint8_t evMask[2][4];
volatile uint8_t evN[2];
volatile uint8_t active = 0;
volatile bool newData = false;
volatile uint8_t evIdx = 0;

uint16_t pwUs[4];

// Start of each period: all outputs go HIGH.
ISR(TIMER1_COMPA_vect) {
  if (newData) { active ^= 1; newData = false; }
  PORTD |= ALL_MASK;
  evIdx = 0;
  OCR1B = evTick[active][0];
}

// Falling edges. Handles edges that land close together in one interrupt.
ISR(TIMER1_COMPB_vect) {
  uint8_t b = active;
  do {
    PORTD &= ~evMask[b][evIdx];
    evIdx++;
  } while (evIdx < evN[b] && evTick[b][evIdx] <= TCNT1 + 8);
  OCR1B = (evIdx < evN[b]) ? evTick[b][evIdx] : 0xFFFF;  // 0xFFFF > TOP: never fires
}

void applyPulseWidths() {
  while (newData) {}  // wait until the ISR has taken the previous update
  uint8_t w = active ^ 1;

  uint8_t order[4] = {0, 1, 2, 3};
  for (uint8_t i = 1; i < 4; i++) {  // insertion sort by pulse width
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

void setPulse(uint8_t ch, long us) {
  pwUs[ch] = (uint16_t)constrain(us, (long)PW_MIN_US, (long)PW_MAX_US);
}

void centerAll() {
  for (uint8_t i = 0; i < 4; i++) setPulse(i, centerUs[i]);
  applyPulseWidths();
}

void printState() {
  for (uint8_t i = 0; i < 4; i++) {
    Serial.print((char)('A' + i));
    Serial.print('=');
    Serial.print(pwUs[i]);
    Serial.print("us(");
    Serial.print(100.0 * pwUs[i] / PERIOD_US, 1);
    Serial.print(i < 3 ? "%)  " : "%)\n");
  }
}

void setup() {
  // Fill both buffers with center values before the timer starts.
  for (uint8_t i = 0; i < 4; i++) setPulse(i, centerUs[i]);
  applyPulseWidths();
  active ^= 1; newData = false;
  applyPulseWidths();
  active ^= 1; newData = false;

  DDRD |= ALL_MASK;          // D4-D7 as outputs
  PORTD &= ~ALL_MASK;

  noInterrupts();
  TCCR1A = 0;
  TCCR1B = _BV(WGM12) | _BV(CS11);   // CTC (TOP = OCR1A), prescaler 8
  OCR1A = PERIOD_TICKS - 1;
  OCR1B = 0xFFFF;
  TCNT1 = 0;
  TIMSK1 = _BV(OCIE1A) | _BV(OCIE1B);
  interrupts();

  Serial.begin(115200);
  Serial.println("Ready v4. Left: w/s/a/d  Right: i/k/j/l  c center, x save, z sweep, +/- step, ? print");
  printState();
}

// Keyboard control (one character per command, case-insensitive):
//   w / s   vertical up / down    (channel VERT_CH: wider / narrower HIGH pulse)
//   d / a   horizontal up / down  (channel HORIZ_CH)
//   c       center all channels
//   + / -   double / halve the step size
//   ?       print state
//   i / k   right stick vertical up / down   (channel VERT2_CH)  - arrow Up/Down in the Python script
//   l / j   right stick horizontal up / down (channel HORIZ2_CH) - arrow Right/Left in the Python script
//   x       save the current values as the new centers (until reset)
const uint8_t VERT_CH = 0;   // channel A = D4  (left stick vertical)
const uint8_t HORIZ_CH = 1;  // channel B = D5  (left stick horizontal)
const uint8_t VERT2_CH = 2;  // channel C = D6  (right stick vertical)
const uint8_t HORIZ2_CH = 3; // channel D = D7  (right stick horizontal)
uint16_t stepUs = 50;

void nudge(uint8_t ch, int delta) {
  setPulse(ch, (long)pwUs[ch] + delta);
  applyPulseWidths();
}

// Sweep test: moves all 4 channels slowly back and forth around their centers
// (+/- SWEEP_US, about 4 s per full cycle) with no keyboard input at all.
// Toggle with 'z'. Use it to prove the controller reads the Uno and not the keyboard.
const int SWEEP_US = 400;
bool sweeping = false;
int sweepOffset = 0;
int sweepDir = 1;
unsigned long lastSweepMs = 0;

void sweepStep() {
  if (millis() - lastSweepMs < 20) return;
  lastSweepMs = millis();
  sweepOffset += sweepDir * 8;
  if (sweepOffset >= SWEEP_US || sweepOffset <= -SWEEP_US) sweepDir = -sweepDir;
  for (uint8_t i = 0; i < 4; i++) setPulse(i, (long)centerUs[i] + sweepOffset);
  applyPulseWidths();
}

void loop() {
  if (sweeping) sweepStep();
  if (!Serial.available()) return;
  char k = tolower(Serial.read());
  switch (k) {
    case 'w': nudge(VERT_CH, +stepUs); break;
    case 's': nudge(VERT_CH, -(int)stepUs); break;
    case 'd': nudge(HORIZ_CH, +stepUs); break;
    case 'a': nudge(HORIZ_CH, -(int)stepUs); break;
    case 'i': nudge(VERT2_CH, +stepUs); break;
    case 'k': nudge(VERT2_CH, -(int)stepUs); break;
    case 'l': nudge(HORIZ2_CH, +stepUs); break;
    case 'j': nudge(HORIZ2_CH, -(int)stepUs); break;
    case 'x':
      for (uint8_t i = 0; i < 4; i++) centerUs[i] = pwUs[i];
      Serial.println("Centers saved (copy these into centerUs[] to keep them):");
      break;
    case 'c': centerAll(); break;
    case '+': if (stepUs < 800) stepUs *= 2; break;
    case '-': if (stepUs > 1) stepUs /= 2; break;
    case 'z':
      sweeping = !sweeping;
      sweepOffset = 0;
      if (!sweeping) centerAll();
      Serial.println(sweeping ? "Sweep ON (z to stop)" : "Sweep OFF, centered");
      break;
    case '?': break;
    default: return;  // ignore newlines and other keys
  }
  Serial.print("step=");
  Serial.print(stepUs);
  Serial.print("us  ");
  printState();
}
