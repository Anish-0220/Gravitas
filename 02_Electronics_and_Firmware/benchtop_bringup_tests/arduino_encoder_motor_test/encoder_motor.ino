#include <Arduino.h>
#include <SoftPWM.h>

struct Motor {
  uint32_t rpwm_pin;
  uint32_t lpwm_pin;
};

// Your exact motor mapping
Motor motors[8] = {
  {PG9,  PG14}, // M1
  {PF15, PF14}, // M2
  {PF13, PD15}, // M3
  {PD14, PA7},  // M4
  {PA6,  PA5},  // M5
  {PB9,  PB8},  // M6
  {PC3,  PC0},  // M7
  {PC1,  PC2}   // M8
};

void setup() {
  Serial.begin(115200);
  while(!Serial);
  
  SoftPWMBegin();
  
  // Initialize all to 0
  for (int i = 0; i < 8; i++) {
    SoftPWMSet(motors[i].rpwm_pin, 0);
    SoftPWMSet(motors[i].lpwm_pin, 0);
  }
  
  Serial.println("Motor Diagnostic Started.");
  Serial.println("Make sure R_EN and L_EN on ALL drivers are connected to 5V!");
}

void loop() {
  for (int i = 0; i < 8; i++) {
    Serial.print("Testing Motor ");
    Serial.println(i + 1);

    // Spin forward at ~50% speed
    SoftPWMSet(motors[i].rpwm_pin, 128); 
    SoftPWMSet(motors[i].lpwm_pin, 0);
    delay(1000);

    // Stop
    SoftPWMSet(motors[i].rpwm_pin, 0); 
    SoftPWMSet(motors[i].lpwm_pin, 0);
    delay(500);
  }
}