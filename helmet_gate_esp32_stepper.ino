/*
  Helmet Gate - ESP32 side (stepper motor version)
  EEEB4023 Group Project: AI-Based Motorcycle Helmet Detection for Residential Gate Access
  Installed at the EXIT gate: the barrier opens only for a rider wearing a helmet.

  Hardware:
    - ESP32 DevKit (USB-C)
    - 28BYJ-48 stepper motor + ULN2003 driver board  (the gate barrier)
    - Traffic-light LED module (GND, R, Y, G)         (yellow = waiting, green = open, red = denied)
    - Trigger: AUTOMATIC - the laptop camera starts the check by itself when a rider appears.
      (The BOOT button on the ESP32 still works as a manual "check now" button for testing.)

  The laptop runs YOLO11 (helmet_gate.py) and talks to this ESP32 over the USB cable (115200 baud).
    ESP32 -> laptop : "CHECK"    only if the BOOT button is pressed (manual test)
    laptop -> ESP32 : "OPEN"     helmet detected   -> barrier up, green LED
                      "DENY"     no helmet         -> barrier stays down, red LED
                      "NORIDER"  nobody detected   -> barrier stays down, red LED

  Barrier: opens by turning 90 degrees ANTICLOCKWISE, closes by turning 90 degrees CLOCKWISE
  (looking at the motor from the shaft side).

  Wiring:
    ULN2003 IN1 -> D13      ULN2003 IN2 -> D14
    ULN2003 IN3 -> D27      ULN2003 IN4 -> D26
    ULN2003 +   -> VIN (5V) ULN2003 -   -> GND
    LED module R -> D25     LED module Y -> D33
    LED module G -> D32     LED module GND -> GND
    Trigger: BOOT button on the board (nothing to wire), or a push button between D4 and GND

  Before powering on, turn the barrier arm by hand to the CLOSED position:
  the ESP32 assumes the arm starts closed.

  Libraries: none needed. Only the "esp32 by Espressif Systems" board package.
*/

// ---------- Settings ----------
const int IN1 = 13, IN2 = 14, IN3 = 27, IN4 = 26;   // ULN2003 inputs
const int RED_LED = 25, YELLOW_LED = 33, GREEN_LED = 32;
const int TRIGGER_PIN = 0;          // 0 = BOOT button on the ESP32. External button on D4: change to 4

const long STEPS_90_DEG   = 1024;   // 28BYJ-48 half-stepping: 4096 steps = 1 turn, so 1024 = 90 degrees
const int  STEP_DELAY_US  = 1200;   // smaller = faster; below ~900 the motor may skip
const int  ANTICLOCKWISE  = 1;      // if "open" turns the arm CLOCKWISE, change this to -1

const unsigned long OPEN_TIME     = 3000;   // ms the barrier stays up (green)
const unsigned long DENY_TIME     = 1000;   // ms the red light stays on
const unsigned long REPLY_TIMEOUT = 8000;   // ms to wait for the laptop's answer

// ------------------------------

// Half-step sequence for the 28BYJ-48 (smoother and stronger than full steps)
const int SEQ[8][4] = {
  {1,0,0,0}, {1,1,0,0}, {0,1,0,0}, {0,1,1,0},
  {0,0,1,0}, {0,0,1,1}, {0,0,0,1}, {1,0,0,1}
};
int seqIndex = 0;
bool gateIsOpen = false;

enum State { IDLE, WAITING, OPENED, DENIED };
State state = IDLE;
unsigned long stateStart = 0;
String rx = "";
bool triggerArmed = true;

void coils(int a, int b, int c, int d) {
  digitalWrite(IN1, a); digitalWrite(IN2, b);
  digitalWrite(IN3, c); digitalWrite(IN4, d);
}

// Move the motor a number of half-steps (+ or -). Turns the coils off afterwards
// so the motor and driver do not heat up (the gearbox holds the arm in place).
void moveSteps(long steps) {
  int dir = steps > 0 ? 1 : -1;
  for (long i = 0; i < labs(steps); i++) {
    seqIndex = (seqIndex + dir + 8) % 8;
    coils(SEQ[seqIndex][0], SEQ[seqIndex][1], SEQ[seqIndex][2], SEQ[seqIndex][3]);
    delayMicroseconds(STEP_DELAY_US);
  }
  coils(0, 0, 0, 0);
}

// Open = 90 degrees anticlockwise, close = 90 degrees clockwise
void raiseBarrier() { if (!gateIsOpen) { moveSteps( ANTICLOCKWISE * STEPS_90_DEG); gateIsOpen = true;  } }
void lowerBarrier() { if (gateIsOpen)  { moveSteps(-ANTICLOCKWISE * STEPS_90_DEG); gateIsOpen = false; } }

void leds(bool r, bool y, bool g) {
  digitalWrite(RED_LED, r); digitalWrite(YELLOW_LED, y); digitalWrite(GREEN_LED, g);
}

// Status message, printed to the Serial Monitor (no LCD in this build)
void show(const char* line1, const char* line2) {
  Serial.print("LOG ");
  Serial.print(line1);
  Serial.print(" - ");
  Serial.println(line2);
}

void goIdle() {
  lowerBarrier();
  leds(false, true, false);                    // yellow = waiting, no motorcycle
  show("Exit gate", "Waiting...");
  state = IDLE;
}

void openGate() {
  leds(false, false, true);
  show("Helmet OK", "Ride safe!");
  raiseBarrier();
  state = OPENED;
  stateStart = millis();
}

void denyEntry(const char* line1, const char* line2) {
  lowerBarrier();
  leds(true, false, false);
  show(line1, line2);
  state = DENIED;
  stateStart = millis();
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd == "OPEN")         openGate();
  else if (cmd == "DENY")    denyEntry("No helmet!", "Wear a helmet");
  else if (cmd == "NORIDER") denyEntry("No rider seen", "Face the camera");
}

// True once per press: the button must be released before it can fire again
bool triggered() {
  if (digitalRead(TRIGGER_PIN) == HIGH) { triggerArmed = true; return false; }
  if (!triggerArmed) return false;
  delay(30);                                   // debounce
  if (digitalRead(TRIGGER_PIN) == LOW) { triggerArmed = false; return true; }
  return false;
}

void setup() {
  Serial.begin(115200);
  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT); pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  coils(0, 0, 0, 0);
  pinMode(RED_LED, OUTPUT); pinMode(YELLOW_LED, OUTPUT); pinMode(GREEN_LED, OUTPUT);
  pinMode(TRIGGER_PIN, INPUT_PULLUP);

  // Start-up check: all LEDs on for 1 second
  leds(true, true, true);
  delay(1000);
  goIdle();
  Serial.println("READY");
}

void loop() {
  // Commands from the laptop
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { handleCommand(rx); rx = ""; }
    else if (c != '\r') rx += c;
  }

  unsigned long now = millis();
  switch (state) {
    case IDLE:
      if (triggered()) {
        Serial.println("CHECK");
        // yellow stays on while the laptop checks the rider
        show("Vehicle detected", "Checking helmet");
        state = WAITING;
        stateStart = now;
      }
      break;

    case WAITING:
      if (now - stateStart > REPLY_TIMEOUT) denyEntry("No reply from", "camera system");
      break;

    case OPENED:
      if (now - stateStart > OPEN_TIME) goIdle();   // after 3 s the barrier comes back down
      break;

    case DENIED:
      if (now - stateStart > DENY_TIME) goIdle();   // red for 1 s, then back to yellow
      break;
  }
}
