# Hardware Wiring & Safety Guide

All GPIO pin numbers below use **BCM numbering** and match `config/settings.yaml`.

## Safety Requirements

1. **Servo power supply**: Power both servos from a **dedicated 5 V DC supply** (minimum 2–3 A). Connect the external supply's `GND` to a Raspberry Pi `GND` pin (**common ground**). Never power servos directly from the Pi 5 V rail.
2. **HC-SR04 echo voltage divider**: The HC-SR04 `ECHO` pin outputs **5 V**, which can damage Raspberry Pi **3.3 V** GPIO pins. Put a resistor voltage divider on **every** `ECHO` line before the Pi GPIO:
   - `ECHO (5 V)` → `R1 = 1 kΩ` → junction → `Pi GPIO`
   - junction → `R2 = 2 kΩ` → `GND`
   - Voltage at GPIO: `5 V × 2 kΩ / (1 kΩ + 2 kΩ) = 3.33 V` (safe for Pi GPIO).
3. **Servo homing**: The edge controller (`edge/main.py`) homes both servos on startup, after each drop, on error, and on shutdown. Keep hands clear of the chute during boot and shutdown.
4. **Sanitary waste scope**: Sanitary waste is **not** handled by the camera/sorter and must be routed to a separate closed container.

## Pin Assignment Table (BCM)

| Component | Signal | Pi BCM Pin | Physical Pin | Notes |
| --- | --- | --- | --- | --- |
| IR Presence Sensor | OUT | GPIO 17 | 11 | Active-low (`active_high: false`) |
| Chute Pan Servo | PWM | GPIO 18 | 12 | External 5 V + common GND |
| Drop Gate Servo | PWM | GPIO 19 | 35 | External 5 V + common GND |
| Wet Bin HC-SR04 | TRIG | GPIO 23 | 16 | Direct 3.3 V output |
| Wet Bin HC-SR04 | ECHO | GPIO 24 | 18 | **Through 1 kΩ / 2 kΩ divider** |
| Dry Bin HC-SR04 | TRIG | GPIO 27 | 13 | Direct 3.3 V output |
| Dry Bin HC-SR04 | ECHO | GPIO 22 | 15 | **Through 1 kΩ / 2 kΩ divider** |
| Special Care Bin HC-SR04 | TRIG | GPIO 5 | 29 | Direct 3.3 V output |
| Special Care Bin HC-SR04 | ECHO | GPIO 6 | 31 | **Through 1 kΩ / 2 kΩ divider** |
| Reject Bin HC-SR04 | TRIG | GPIO 13 | 33 | Direct 3.3 V output |
| Reject Bin HC-SR04 | ECHO | GPIO 26 | 37 | **Through 1 kΩ / 2 kΩ divider** |

## Wiring Schematic (ASCII)

```text
 External 5 V (2-3 A)
   +5 V ───────────────────┬───────────────┐
                           │               │
                     [Chute Servo]    [Gate Servo]
                      PWM  GND         PWM  GND
                       │    │           │    │
                       │    └─────┬─────┼────┴── Pi GND (Pin 6) [COMMON GND]
                       │          │     │
  Raspberry Pi 4 / 5   │          │     │
   GPIO 18 (Pin 12) ───┘          │     │
   GPIO 19 (Pin 35) ──────────────┼─────┘
                                  │
   GPIO 17 (Pin 11) ─────── [IR Presence Sensor OUT] (3.3 V / 5 V module per datasheet)

   For each bin HC-SR04 (example: wet bin):
   Pi 5 V (Pin 2)   ─────── VCC
   Pi GND           ─────── GND
   GPIO 23 (Pin 16) ─────── TRIG
   GPIO 24 (Pin 18) ───────(node)──[1 kΩ]── ECHO (5 V)
                              │
                           [2 kΩ]
                              │
                             GND

   Pi Camera Module ─────── CSI ribbon connector (Picamera2)
```

## Raspberry Pi Virtual Environment Setup

On Raspberry Pi OS, create the virtual environment with `--system-site-packages` so `picamera2` (installed via `apt`) remains importable:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install gpiozero RPi.GPIO ncnn
```

Verify the camera before running the sorting loop:

```bash
python -c "from picamera2 import Picamera2; print('Picamera2 OK')"
```

## Mechanical Calibration

Before unattended runs, update `hardware.servos.bin_angles`, `gate_closed_angle`, `gate_open_angle`, `bin_height_cm`, and `sensor_offset_cm` in `config/settings.yaml` to match your prototype enclosure.
