/**
 * Single-Motor Target Testing Script (SPI Conflicts Resolved)
 * DIRECTIONS: Change the TARGET_MOTOR number below to any value from 1 to 8,
 * then upload the code to spin just that specific motor.
 */

// === CHANGE THIS NUMBER TO SELECT YOUR MOTOR (1 to 8) ===
const int TARGET_MOTOR = 7; 
// ========================================================

// Explicit Pin Mapping (All clearly labeled on your Nucleo board)
const int M1_L = 1;  const int M1_R = 0;   // Motor 1 -> D1, D0
const int M2_L = 3;  const int M2_R = 2;   // Motor 2 -> D3, D2
const int M3_L = 5;  const int M3_R = 4;   // Motor 3 -> D5, D4
const int M4_L = 6;  const int M4_R = 7;   // Motor 4 -> D6, D7
const int M5_L = 9;  const int M5_R = 8;   // Motor 5 -> D9, D8
const int M6_L = 11; const int M6_R = 10;  // Motor 6 -> D11, D10

// REMAPPED TO VISIBLE ANALOG HEADERS (SPI BUS BYPASSED):
const int M7_L = A3; const int M7_R = A2;  // Motor 7 -> Left to A3, Right to A2
const int M8_L = A1; const int M8_R = A0;  // Motor 8 -> Left to A1, Right to A0

void setup() {
  Serial.begin(115200);

  // Initialize all 16 pins as outputs
  pinMode(M1_L, OUTPUT); pinMode(M1_R, OUTPUT);
  pinMode(M2_L, OUTPUT); pinMode(M2_R, OUTPUT);
  pinMode(M3_L, OUTPUT); pinMode(M3_R, OUTPUT);
  pinMode(M4_L, OUTPUT); pinMode(M4_R, OUTPUT);
  pinMode(M5_L, OUTPUT); pinMode(M5_R, OUTPUT);
  pinMode(M6_L, OUTPUT); pinMode(M6_R, OUTPUT);
  pinMode(M7_L, OUTPUT); pinMode(M7_R, OUTPUT);
  pinMode(M8_L, OUTPUT); pinMode(M8_R, OUTPUT);

  // Hard stop everything immediately on boot
  allMotorsStop();

  Serial.print("System Armed. Targeting ONLY Motor ");
  Serial.println(TARGET_MOTOR);
}

void loop() {
  // Always enforce a clean baseline layout first
  allMotorsStop();

  // Activate only the selected target motor at 50% speed (~128 PWM)
  if (TARGET_MOTOR == 1)      { analogWrite(M1_R, 128); }
  else if (TARGET_MOTOR == 2) { analogWrite(M2_R, 128); }
  else if (TARGET_MOTOR == 3) { analogWrite(M3_R, 128); }
  else if (TARGET_MOTOR == 4) { analogWrite(M4_R, 128); }
  else if (TARGET_MOTOR == 5) { analogWrite(M5_R, 128); }
  else if (TARGET_MOTOR == 6) { analogWrite(M6_R, 128); }
  else if (TARGET_MOTOR == 7) { analogWrite(M7_R, 128); }
  else if (TARGET_MOTOR == 8) { analogWrite(M8_R, 128); }

  delay(1000); // Keep running the targeted command line smoothly
}

// Helper function to keep unselected lines entirely low
void allMotorsStop() {
  analogWrite(M1_L, 0); analogWrite(M1_R, 0);
  analogWrite(M2_L, 0); analogWrite(M2_R, 0);
  analogWrite(M3_L, 0); analogWrite(M3_R, 0);
  analogWrite(M4_L, 0); analogWrite(M4_R, 0);
  analogWrite(M5_L, 0); analogWrite(M5_R, 0);
  analogWrite(M6_L, 0); analogWrite(M6_R, 0);
  analogWrite(M7_L, 0); analogWrite(M7_R, 0);
  analogWrite(M8_L, 0); analogWrite(M8_R, 0);
}