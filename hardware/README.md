# Hardware

One coil, one steel slug, and a circuit that switches the coil current for a set number of milliseconds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="schematic-dark.svg">
  <img src="schematic-light.svg" alt="Coil driver schematic. A 20 to 40 V supply feeds the coil through a fuse and a switch. An IRLZ44N MOSFET driven from Arduino pin D9 switches the low side. A flyback diode sits across the coil and a 0.075 ohm shunt sits in the source.">
</picture>

## Parts

| Ref. | Part | Value | Job |
|---|---|---|---|
| V1 | DC supply | 20–40 V | Powers the coil |
| F1 | Fuse | 15 A | Overcurrent protection |
| SW1 | DC switch | 15 A, 40 V or more | Disconnects the supply by hand |
| L1 | Coil | 300 turns of 0.8 mm enamelled copper, 55 mm long | Makes the field |
| D1 | Flyback diode | SDURF2060CT, 20 A, 600 V, ultrafast | Carries the coil current after switch-off |
| Q1 | N-channel MOSFET | IRLZ44N, logic level, 55 V | Switches the coil |
| R1 | Gate resistor | 100 Ω, ¼ W | Limits the gate current |
| R2 | Pull-down resistor | 10 kΩ, ¼ W | Keeps the MOSFET off while the Arduino starts |
| Rs | Current shunt | 2 × 0.15 Ω in parallel, 5 W each | 0.075 Ω, so I = V / 0.075 |
| J1 | BNC connector | screw terminal | Connects an oscilloscope to the shunt |
| U1 | Arduino Uno | pin D9 | Sets the pulse length |

The slug is cut from a steel nail: 18.5 mm long, 3.1 mm in diameter, 0.703 g.

## Board

Built on perforated board. The supply, the Arduino ground, R2 and the scope ground meet at one point under the shunt, so the coil current does not flow through the signal ground.

<img src="board_layout.png" width="560" alt="Layout of the perforated board with the supply, fuse, switch, coil, flyback diode, Arduino, MOSFET, resistors, shunt and scope connector">

## Firing

Load [`coilgun_pulse/coilgun_pulse.ino`](coilgun_pulse/coilgun_pulse.ino) and open the Serial Monitor at 115200 baud.

| Send | What happens |
|---|---|
| a number, for example `45` | Sets the pulse to 45 ms. Values above 100 are ignored. |
| `p` | Fires one pulse. The next one is blocked for 2 seconds. |

The pulse is 100 ms after a reset, so set the length before the first shot.

The target current is 4 A. The current waveform was not recorded, so the models assume a steady 4 A for the whole pulse. [Section 5.3 of the report](../Report.pdf) shows how much a different current would change the predicted speeds.
