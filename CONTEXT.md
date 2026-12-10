# Project Context — Autonomous DJI Avata (Duke University)

## Goal
Fly an original DJI Avata autonomously above the rainforest canopy. The plan uses computer vision on the live FPV feed (mirrored from the DJI FPV Goggles to a computer). Software on the computer decides where to fly and sends the commands.

## Constraints
- **Drone:** original DJI Avata. It can't be replaced, so nothing on it may be modified in a way that risks it.
- **Extra hardware budget:** about $300.
- **Hardware we own:** DJI FPV Goggles, DJI FPV Remote Controller 2, DJI Motion Controller.
- DJI offers no official SDK for the Avata, so control has to go through the controller hardware.

## Control approach: hardware stick injection
1. Open the FPV Remote Controller 2 and find the wires from each gimbal (stick) sensor to the main board.
2. We measured these signals with an oscilloscope. They are **PWM**.
3. A microcontroller (Arduino-class) generates replacement signals for each axis. The PC sends it target stick positions over USB serial.

Pipeline:
```
Goggles video → PC (computer vision + navigation) → USB serial → microcontroller
   → PWM, matched to the original stick signals → controller main board → DJI radio link → Avata
```

## Arduino feasibility: notes
- **Yes, it's feasible.** Most microcontrollers can generate PWM. To work, it must match the original signal:
  - **Frequency.** Measure it on the scope. The Arduino's default `analogWrite` runs at about 490 or 980 Hz, so it may need timer configuration or a different board.
  - **Duty-cycle range.** Record the duty cycle at full low, center, and full high for each axis. Map commands only inside that range.
  - **Voltage amplitude.** The controller logic is probably 3.3 V. **A 5 V Arduino (Uno/Nano) can damage the controller board.** Use a 3.3 V board or level shifting.
  - **Polarity and idle state.** Match these too.
- **Common ground.** The microcontroller GND must connect to the controller GND.
- **If an axis is really an analog voltage** (for example a Hall sensor), use a DAC instead: MCP4728, 4 channels, I²C. An RC low-pass filter on a PWM output also works.
- **Recommended boards:** Teensy 4.0 (about $25; flexible PWM frequency and resolution, 3.3 V) or ESP32 (about $10; LEDC PWM, 3.3 V). Avoid 5 V AVR boards unless you add level shifting.
- **Channels:** at least 4 axes (throttle, yaw, pitch, roll). Possibly add switches/buttons later, such as flight mode and return-to-home.

## Safety requirements
- **Manual takeover:** use an analog switch or relay (for example TS5A23157 or CD4053) so a physical toggle hands control between the real sticks and the microcontroller. The default is the real sticks.
- **Failsafe:** if serial heartbeat from the PC is lost, the microcontroller outputs centered sticks and stays out of the throttle-cut position. Then the system falls back to manual control.
- **Bench test first:** remove the propellers and watch the stick display in the goggles before any flight.
- **Calibration:** the controller may flag errors if signals go out of range at startup. Recalibrate the sticks in the DJI app if needed.
- **Regulations:** follow FAA Part 107 (or local rules for the field site) and keep visual line of sight. Duke's drone use policy and research approvals also apply.

## Measurements so far
- Each stick module has 6 wires: 2× GND, 2× 5 V, and 1 signal wire per axis (vertical and horizontal).
- **Scope confirmed real PWM** (TDS1012, one axis): **340 Hz** (period ≈ 2.94 ms), square wave from about 0 V to about 3.3 V. The 3.72 V max reading is edge overshoot. The duty cycle is the HIGH time. In that capture, the positive width was 2.57 ms (≈ 87%); the stick position wasn't recorded.
- The earlier "0.5 V to 3.224 V" reading was most likely an *average* (meter or DC mean), which works out to a duty of roughly 15%–98%. This still needs to be confirmed by measuring the positive width.
- Conclusion: the signal is 3.3 V logic. The MCP4728 DAC is **not** needed for this signal.

## Current bench setup (manual control from PC)
- Arduino Uno R3 generates 4 PWM channels at 340 Hz on D4–D7 using Timer1 (0.5 µs resolution).
- Firmware: `firmware/stick_pwm_test/stick_pwm_test.ino`. Single-key serial commands at 115200 baud: `w`/`s` change vertical (channel A, D4) and `a`/`d` change horizontal (channel B, D5); "up" means a wider HIGH pulse, which raises the average voltage. `i`/`k`/`j`/`l` move the right stick (channel C vertical on D6, channel D horizontal on D7); the Python script maps the arrow keys to these. `x` saves the current values as centers until reset, `c` centers all channels, `+`/`-` change the step (default 50 µs), `?` prints the state.
- Open issue (2026-11-12): with every channel at 1435 µs, the left stick reads **top center**. The left vertical is probably throttle (Mode 2), and its rest value, polarity or wiring differs from the other axes.
- Finding (2026-11-12): with the Uno **unplugged**, the left stick still showed "up" and still followed WASD in DJI Virtual Flight. The sim was reading the PC keyboard directly, so earlier "working" tests did **not** prove the controller was reading the Uno. Use the `z` sweep test (no keyboard input, sim window focused) to verify.
- PC side: `python tools/keyboard_control.py COMx` (needs pyserial, Windows only). Keys are sent live without Enter, and `q` centers the sticks and quits.
  - Default center is the **average of `PW_MIN_US` and `PW_MAX_US`**: (441 + 2882) / 2 = 1661 µs high (56.5% duty, about 1.86 V average) on the 3.3 V, 2941 µs signal. It applies to all channels (both axes of both sticks) for now. It replaced the earlier custom center of 1.61 V / 1435 µs.
  - `PW_MIN_US`, `PW_MAX_US` and the per-axis centers are **placeholders** until they are measured.
- Wiring, per channel: Uno pin → 1 kΩ → junction → 2 kΩ → GND. The junction goes to the controller-board side of the stick signal wire, giving about 3.33 V high. The stick's own signal wire is disconnected.
- Uno GND → controller GND (common ground). The controller's 5 V rail is **not** connected to the Uno.
- `firmware/stick_dac_test/` is obsolete because the signal is PWM, not analog.

## Open questions / to measure
- [ ] Exact PWM frequency, amplitude, and duty range for each axis
- [ ] Do the stick sensors have their own board/MCU, or is that raw sensor output?
- [ ] Video capture path: goggles → PC (USB-C mirroring) latency
- [ ] Which CV approach to use for canopy-height/obstacle estimation
