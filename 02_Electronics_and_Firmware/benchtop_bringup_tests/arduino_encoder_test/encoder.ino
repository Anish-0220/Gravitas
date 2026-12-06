#include <Arduino.h>

// Hardware Encoder Pins
#define ENCODER_PIN_A PE9
#define ENCODER_PIN_B PE11

// --- ENCODER MATH ---
// ⚠️ CHANGE THIS to match the exact PPR printed on your encoder's label!
#define ENCODER_PPR 600 

// Because we use TI12 mode (Quadrature X4 decoding), we multiply by 4
#define COUNTS_PER_REVOLUTION (ENCODER_PPR * 4.0) 
// --------------------

HardwareTimer *MyTim;

int32_t absolutePosition = 0;
uint16_t lastCount = 0;
unsigned long lastPrintTime = 0;

void setup() {
  Serial.begin(115200);
  while (!Serial); 

  MyTim = new HardwareTimer(TIM1);

  // Pin Routing
  MyTim->setMode(1, TIMER_INPUT_CAPTURE_RISING, ENCODER_PIN_A);
  MyTim->setMode(2, TIMER_INPUT_CAPTURE_RISING, ENCODER_PIN_B);

  // Register Override for Hardware Encoder Mode 3
  TIM1->SMCR &= ~TIM_SMCR_SMS;   
  TIM1->SMCR |= (TIM_SMCR_SMS_0 | TIM_SMCR_SMS_1); 

  MyTim->setOverflow(0xFFFF); 
  MyTim->resume();

  lastCount = MyTim->getCount();

  Serial.println("Encoder Initialized. Tracking Rotations...");
}

void loop() {
  // Read instant 16-bit hardware counter
  uint16_t currentCount = MyTim->getCount();

  // Calculate delta to handle the 16-bit rollover
  int16_t delta = (int16_t)(currentCount - lastCount); 
  absolutePosition += delta;
  lastCount = currentCount;

  // Calculate total rotations (will give a decimal like 2.5 for two-and-a-half turns)
  float rotations = absolutePosition / COUNTS_PER_REVOLUTION;

  bool direction = (TIM1->CR1 & TIM_CR1_DIR); 

  // Print execution every 100ms
  if (millis() - lastPrintTime >= 100) {
    lastPrintTime = millis();
    
    Serial.print("Abs Pos: ");
    Serial.print(absolutePosition);
    
    // Print the rotations to 2 decimal places
    Serial.print(" | Rotations: ");
    Serial.print(rotations, 2); 
    
    Serial.print(" | Dir: ");
    Serial.println(direction ? "CCW" : "CW");
  }
}