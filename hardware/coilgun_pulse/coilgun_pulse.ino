// Coilgun pulse control
// Q1 gate on D9 (through R1 = 100 ohm).
// Serial Monitor at 115200 baud:
//   p        -> fire one pulse with the current length
//   number   -> set the pulse length in ms (for example 20)

const int GATE = 9;                       // MOSFET gate
const unsigned long COOLDOWN_MS = 2000;   // rest between shots
const int MAX_MS = 100;
int pulseMs = 100;                        // default pulse length in ms
unsigned long lastShot = 0;

void setup() {
  pinMode(GATE, OUTPUT);
  digitalWrite(GATE, LOW);                // MOSFET off at start
  Serial.begin(115200);
  Serial.println("Send 'p' to fire, or a number to set the pulse in ms");
}

void loop() {
  if (!Serial.available()) return;
  if (isDigit(Serial.peek())) {
    int v = Serial.parseInt();
    if (v > 0 && v <= MAX_MS) {
      pulseMs = v;
      Serial.print("Pulse set to "); Serial.print(pulseMs); Serial.println(" ms");
    }
    return;
  }
  char c = Serial.read();
  if (c == 'p') {
    if (millis() - lastShot < COOLDOWN_MS) {
      Serial.println("Wait, cooling down");
      return;
    }
    digitalWrite(GATE, HIGH);             // coil ON
    delay(pulseMs);
    digitalWrite(GATE, LOW);              // coil OFF
    lastShot = millis();
    Serial.print("Fired "); Serial.print(pulseMs); Serial.println(" ms");
  }
}
