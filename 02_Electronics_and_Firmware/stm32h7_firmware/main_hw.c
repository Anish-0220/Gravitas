/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */
typedef enum {
    MOTOR_BRAKE = 0,
    MOTOR_FORWARD,
    MOTOR_REVERSE,
    MOTOR_FREEWHEEL
} MotorDir_t;

// Binary Command Packet from Host (39 bytes total)
#pragma pack(push, 1)
typedef struct {
    uint16_t header;        // 0xABCD
    uint8_t  msg_type;      // 0x01
    uint8_t  seq_num;       // 0..255
    uint8_t  control_mode;  // 0x00: IDLE, 0x01: ACTIVE, 0x02: CALIB, 0xFF: ESTOP
    float    tensions[8];   // Desired tensions in N (Little Endian)
    uint16_t crc16;         // CRC-16-CCITT across bytes 0..36
} BinaryCmdPacket_t;

// Binary Telemetry Packet to Host (78 bytes total)
typedef struct {
    uint16_t header;        // 0xDCBA
    uint8_t  msg_type;      // 0x10
    uint8_t  seq_num;       // 0..255
    uint32_t timestamp_ms;  // HAL_GetTick()
    uint32_t sys_status;    // Status bitmask
    int32_t  encoder_ticks[8];
    float    encoder_vel[8];
    uint16_t crc16;
} BinaryTlmPacket_t;
#pragma pack(pop)
/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
// PCA9685 I2C Address (Default is 0x40, shifted left for HAL 8-bit format = 0x80)
#define PCA9685_I2C_ADDR            (0x40 << 1)
#define PCA9685_MODE1               0x00
#define PCA9685_PRESCALE            0xFE
#define PCA9685_LED0_ON_L           0x06

// MOTOR & DISPLACEMENT CONSTANTS:
// r_pulley = 25.0 mm (diameter = 50 mm), 2400 CPR -> (2 * pi * 25) / 2400 = 0.06544984695 mm/tick
#define MM_PER_TICK                 0.06544984695f

// Motor & Encoder Polarity Configuration:
// Physical hardware connection: Positive drive (RPWM / MOTOR_FORWARD) pulls cable INSIDE (Retracts/Shortens).
// Negative drive (LPWM / MOTOR_REVERSE) spools cable OUT (Extends/Lengthens).
//
// Encoder mounting polarity:
// Top Encoders (M1, M2, M5, M6 / Axis 0, 1, 4, 5): +ve ticks when spooled OUT -> Polarity = +1.0f
// Bottom Encoders (M3, M4, M7, M8 / Axis 2, 3, 6, 7): -ve ticks when spooled OUT (upside down) -> Polarity = -1.0f
const float ENCODER_POLARITY_MAP[8] = {
    +1.0f,  // M1 (Axis 0): Top Front-Left
    +1.0f,  // M2 (Axis 1): Top Back-Left
    -1.0f,  // M3 (Axis 2): Bottom Back-Left
    -1.0f,  // M4 (Axis 3): Bottom Front-Left
    +1.0f,  // M5 (Axis 4): Top Back-Right
    +1.0f,  // M6 (Axis 5): Top Front-Right
    -1.0f,  // M7 (Axis 6): Bottom Back-Right
    -1.0f   // M8 (Axis 7): Bottom Front-Right
};

// Encoder tick scale compensation:
// M1-M6 use regular TIM in 4x quadrature mode = 2400 CPR -> scale 1.0
// M7, M8 use LPTIM encoder mode (2x counting) = 1200 CPR -> scale 2.0 to match
const float ENCODER_SCALE_MAP[8] = {
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,  // M1-M6: Regular TIM (4x = 2400 CPR)
    2.0f, 2.0f                              // M7, M8: LPTIM (2x = 1200 CPR) -> 2x correction
};

#define MOTOR_DIR_PULL_INSIDE       MOTOR_FORWARD
#define MOTOR_DIR_SPOOL_OUT         MOTOR_REVERSE

// Ideal physical resting cable lengths (Geometric rest state at Z = -121mm for 320x320x320 mm rig with 180x80x78 mm end-effector):
// Top Motors (M1,M2,M5,M6 / Axis 0,1,4,5): 279.04 mm
// Bottom Motors (M3,M4,M7,M8 / Axis 2,3,6,7): 138.92 mm
#define INITIAL_LENGTH_TOP_MM       279.04f
#define INITIAL_LENGTH_BOTTOM_MM    138.92f

// Cable axial stiffness: k_cable = 10000 N/m = 10.0 N/mm (matches physical 10 N/mm springs)
#define CABLE_STIFFNESS_K           10.0f

// Closed-loop controller parameters:
#define DEADBAND_MM                 1.50f   // Positional deadband (~18 ticks) — avoids hunting and slack spooling on floor contact
#define KP_LENGTH                   220.0f  // Proportional gain: PWM Duty per mm error (softened from 300 to protect actuator brackets)
#define MIN_PWM_DUTY                1350    // Breakaway torque duty cycle (~33% of 4095) for 12V JGY370 under cable tension
#define MAX_PWM_DUTY                3000    // Maximum PWM duty cycle (capped at 73% of 4095 to prevent mechanical actuator overload)

// UART Ring Buffer Size
#define RX_RING_BUFFER_SIZE         512

// MOTOR TEST CONFIGURATION (bench testing fallback):
// Set TEST_AXIS = -1 to skip boot self-test, any other value to run it
#define TEST_AXIS                   (-1)
#define TEST_DUTY_CYCLE             2450
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

I2C_HandleTypeDef hi2c1;

LPTIM_HandleTypeDef hlptim1;
LPTIM_HandleTypeDef hlptim2;

TIM_HandleTypeDef htim1;
TIM_HandleTypeDef htim2;
TIM_HandleTypeDef htim3;
TIM_HandleTypeDef htim4;
TIM_HandleTypeDef htim5;
TIM_HandleTypeDef htim8;
TIM_HandleTypeDef htim13;
TIM_HandleTypeDef htim14;
TIM_HandleTypeDef htim16;
TIM_HandleTypeDef htim17;

UART_HandleTypeDef huart3;

/* USER CODE BEGIN PV */
typedef struct {
    uint8_t rpwm_channel;
    uint8_t lpwm_channel;
} PCA_MotorChannel_t;

// PCA9685 Channel Mapping (0-indexed)
const PCA_MotorChannel_t CDPR_PCA_Map[8] = {
    {1,  0},  // Motor 1 (Axis 0): RPWM = Ch 1,  LPWM = Ch 0
    {2,  3},  // Motor 2 (Axis 1): RPWM = Ch 2,  LPWM = Ch 3
    {6,  7},  // Motor 3 (Axis 2): RPWM = Ch 6,  LPWM = Ch 7
    {5,  4},  // Motor 4 (Axis 3): RPWM = Ch 5,  LPWM = Ch 4
    {9,  8},  // Motor 5 (Axis 4): RPWM = Ch 9,  LPWM = Ch 8
    {11, 10}, // Motor 6 (Axis 5): RPWM = Ch 11, LPWM = Ch 10
    {13, 12}, // Motor 7 (Axis 6): RPWM = Ch 13, LPWM = Ch 12
    {15, 14}  // Motor 8 (Axis 7): RPWM = Ch 15, LPWM = Ch 14
};

// Ideal calibrated baseline lengths (mm) for Motors 1..8 (320x320x320 mm frame):
// Top Motors: M1 (Top FL), M2 (Top BL), M5 (Top BR), M6 (Top FR) = 279.04 mm
// Bottom Motors: M3 (Bot BL), M4 (Bot FL), M7 (Bot BR), M8 (Bot FR) = 138.92 mm
const float BASE_LENGTH_MM[8] = {
    INITIAL_LENGTH_TOP_MM,     // Motor 1 (Axis 0): Top Front-Left
    INITIAL_LENGTH_TOP_MM,     // Motor 2 (Axis 1): Top Back-Left
    INITIAL_LENGTH_BOTTOM_MM,  // Motor 3 (Axis 2): Bottom Back-Left
    INITIAL_LENGTH_BOTTOM_MM,  // Motor 4 (Axis 3): Bottom Front-Left
    INITIAL_LENGTH_TOP_MM,     // Motor 5 (Axis 4): Top Back-Right
    INITIAL_LENGTH_TOP_MM,     // Motor 6 (Axis 5): Top Front-Right
    INITIAL_LENGTH_BOTTOM_MM,  // Motor 7 (Axis 6): Bottom Back-Right
    INITIAL_LENGTH_BOTTOM_MM   // Motor 8 (Axis 7): Bottom Front-Right
};

// =========================================================================
// REAL-TIME CABLE LENGTH & ENCODER STATE ARRAYS
// =========================================================================
volatile int32_t absolute_positions[8] = {0};
volatile float current_length_mm[8] = {
    INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_BOTTOM_MM, INITIAL_LENGTH_BOTTOM_MM,
    INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_BOTTOM_MM, INITIAL_LENGTH_BOTTOM_MM
};
volatile float target_length_mm[8] = {
    INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_BOTTOM_MM, INITIAL_LENGTH_BOTTOM_MM,
    INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_TOP_MM, INITIAL_LENGTH_BOTTOM_MM, INITIAL_LENGTH_BOTTOM_MM
};
volatile float target_tension_n[8] = {5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f};
volatile float motor_vel_rads[8] = {0.0f};
volatile uint16_t debug_pwm[8] = {0};

// System control & serial states
volatile uint8_t system_control_mode = 0x00; // 0x00: IDLE, 0x01: ACTIVE, 0x02: CALIB, 0xFF: ESTOP
volatile uint32_t last_packet_time_ms = 0;
volatile bool serial_active = false;
volatile bool host_uses_binary = false;
static uint8_t tlm_seq_counter = 0;

// UART Ring Buffer variables
uint8_t rx_byte = 0;
uint8_t rx_ring_buf[RX_RING_BUFFER_SIZE];
volatile uint16_t rx_head = 0;
volatile uint16_t rx_tail = 0;

// Diagnostic & live state tracking
volatile uint32_t rx_packet_count = 0;
volatile HAL_StatusTypeDef last_i2c_status = HAL_OK;

// =========================================================================
// RUNTIME LIVE CONTROLS (Modify these directly in Live Expressions)
// =========================================================================
volatile int8_t selected_motor = -1;
volatile uint16_t motor_speed = 2450;
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MPU_Config(void);
static void MX_GPIO_Init(void);
static void MX_LPTIM1_Init(void);
static void MX_LPTIM2_Init(void);
static void MX_TIM1_Init(void);
static void MX_TIM2_Init(void);
static void MX_TIM3_Init(void);
static void MX_TIM4_Init(void);
static void MX_TIM5_Init(void);
static void MX_TIM8_Init(void);
static void MX_TIM13_Init(void);
static void MX_TIM14_Init(void);
static void MX_TIM16_Init(void);
static void MX_TIM17_Init(void);
static void MX_I2C1_Init(void);
static void MX_USART3_UART_Init(void);

/* USER CODE BEGIN PFP */
void PCA9685_Init(I2C_HandleTypeDef *hi2c, uint16_t freq_hz);
void PCA9685_SetDuty(I2C_HandleTypeDef *hi2c, uint8_t channel, uint16_t duty);
void Motor_SetDrive(uint8_t axis_idx, MotorDir_t dir, uint16_t pwm_duty);
void Read_All_Encoders(void);
void ClosedLoop_Control_Step(void);
void UART_Poll_Direct(void);
void UART_Process_Incoming(void);
void Send_Telemetry_Packet(void);
void Scan_I2C_Bus(void);
void Run_Motor_Diagnostic_Pulse(void);
uint16_t Calculate_CRC16(const uint8_t *data, uint16_t length);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/**
  * @brief  Calculates CRC-16-CCITT (Poly: 0x1021, Init: 0xFFFF)
  */
uint16_t Calculate_CRC16(const uint8_t *data, uint16_t length) {
    uint16_t crc = 0xFFFF;
    for (uint16_t i = 0; i < length; i++) {
        crc ^= ((uint16_t)data[i]) << 8;
        for (uint8_t j = 0; j < 8; j++) {
            if (crc & 0x8000) {
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF;
            } else {
                crc = (crc << 1) & 0xFFFF;
            }
        }
    }
    return crc;
}

/**

  * @brief  Scans the I2C1 bus (PB8/PB9) and transmits results over UART3
  */
void Scan_I2C_Bus(void) {
    char msg[128];
    snprintf(msg, sizeof(msg), "\r\n[I2C_SCAN] Scanning I2C1 bus (PB8/PB9)...\r\n");
    HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 100);

    uint8_t found = 0;
    for (uint8_t addr = 1; addr < 128; addr++) {
        HAL_StatusTypeDef res = HAL_I2C_IsDeviceReady(&hi2c1, (addr << 1), 2, 10);
        if (res == HAL_OK) {
            snprintf(msg, sizeof(msg), "[I2C_SCAN] -> Found device at 7-bit addr: 0x%02X (8-bit: 0x%02X)%s\r\n",
                     addr, (addr << 1), (addr == 0x40) ? " [PCA9685 PWM Controller]" : "");
            HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 100);
            found++;
        }
    }
    if (found == 0) {
        snprintf(msg, sizeof(msg), "[I2C_SCAN] WARNING: No I2C devices responded! Check VCC/GND/PB8/PB9.\r\n");
        HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 100);
    }
}

/**
  * @brief  Sequentially pulses each motor for 200ms to verify BTS7960 and motor wiring
  */
void Run_Motor_Diagnostic_Pulse(void) {
    char msg[64];
    for (uint8_t i = 0; i < 8; i++) {
        snprintf(msg, sizeof(msg), "[TEST] Pulsing Motor %d (RPWM Ch %d)...\r\n", i + 1, CDPR_PCA_Map[i].rpwm_channel);
        HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 100);
        Motor_SetDrive(i, MOTOR_DIR_PULL_INSIDE, 2000);
        HAL_Delay(200);
        Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
        HAL_Delay(100);
    }
    snprintf(msg, sizeof(msg), "[TEST] Motor pulse test complete.\r\n");
    HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 100);
}

/**
  * @brief  Initializes the PCA9685 PWM Expander over I2C
  */
void PCA9685_Init(I2C_HandleTypeDef *hi2c, uint16_t freq_hz) {
    // 1. Sleep mode to modify prescaler (MODE1: SLEEP=1, ALLCALL=1)
    uint8_t sleep_cmd = 0x11;
    last_i2c_status = HAL_I2C_Mem_Write(hi2c, PCA9685_I2C_ADDR, PCA9685_MODE1, I2C_MEMADD_SIZE_8BIT, &sleep_cmd, 1, 100);

    // 2. Prescale = round(25MHz / (4096 * freq)) - 1
    // For 200 Hz: round(25000000 / (4096 * 200)) - 1 = 30 (0x1E)
    uint8_t prescale = (uint8_t)((25000000.0f / (4096.0f * (float)freq_hz)) + 0.5f) - 1;
    HAL_I2C_Mem_Write(hi2c, PCA9685_I2C_ADDR, PCA9685_PRESCALE, I2C_MEMADD_SIZE_8BIT, &prescale, 1, 100);

    // 3. Wake up with Auto-Increment enabled (MODE1 = 0x21)
    uint8_t wake_cmd = 0x21;
    HAL_I2C_Mem_Write(hi2c, PCA9685_I2C_ADDR, PCA9685_MODE1, I2C_MEMADD_SIZE_8BIT, &wake_cmd, 1, 100);
    HAL_Delay(5);

    // 4. Set MODE2: TOTEM POLE / PUSH-PULL output structure (OUTDRV = bit 2 = 1)
    // CRITICAL: BTS7960 optocouplers require active HIGH push-pull driver!
    uint8_t mode2_cmd = 0x04;
    HAL_I2C_Mem_Write(hi2c, PCA9685_I2C_ADDR, 0x01, I2C_MEMADD_SIZE_8BIT, &mode2_cmd, 1, 100);

    // 5. Turn ALL channels OFF initially (All LED OFF registers: 0xFA..0xFD)
    uint8_t all_off[4] = {0x00, 0x00, 0x00, 0x10}; // bit 4 of OFF_H is FULL_OFF
    HAL_I2C_Mem_Write(hi2c, PCA9685_I2C_ADDR, 0xFA, I2C_MEMADD_SIZE_8BIT, all_off, 4, 100);
}

/**
  * @brief  Sets 12-bit duty cycle (0-4095) for a specific PCA9685 channel
  */
void PCA9685_SetDuty(I2C_HandleTypeDef *hi2c, uint8_t channel, uint16_t duty) {
    if (channel > 15) return;
    if (duty > 4095) duty = 4095;

    uint8_t data[4];
    if (duty == 0) {
        // Full OFF: bit 4 of LED_OFF_H = 1
        data[0] = 0x00; // ON_L
        data[1] = 0x00; // ON_H
        data[2] = 0x00; // OFF_L
        data[3] = 0x10; // OFF_H (bit 4: FULL OFF)
    } else if (duty >= 4095) {
        // Full ON: bit 4 of LED_ON_H = 1
        data[0] = 0x00; // ON_L
        data[1] = 0x10; // ON_H (bit 4: FULL ON)
        data[2] = 0x00; // OFF_L
        data[3] = 0x00; // OFF_H
    } else {
        // Normal PWM: ON at tick 0, OFF at tick `duty`
        data[0] = 0x00;                          // ON_L
        data[1] = 0x00;                          // ON_H
        data[2] = (uint8_t)(duty & 0xFF);        // OFF_L
        data[3] = (uint8_t)((duty >> 8) & 0x0F); // OFF_H
    }

    last_i2c_status = HAL_I2C_Mem_Write(hi2c, PCA9685_I2C_ADDR, PCA9685_LED0_ON_L + (4 * channel), I2C_MEMADD_SIZE_8BIT, data, 4, 100);
}

/**
  * @brief  Commands an individual BTS7960 motor axis via PCA9685
  */
void Motor_SetDrive(uint8_t axis_idx, MotorDir_t dir, uint16_t pwm_duty) {
    if (axis_idx > 7) return;
    if (pwm_duty > 4095) pwm_duty = 4095;

    uint8_t rpwm_ch = CDPR_PCA_Map[axis_idx].rpwm_channel;
    uint8_t lpwm_ch = CDPR_PCA_Map[axis_idx].lpwm_channel;

    switch(dir) {
        case MOTOR_FORWARD:
            PCA9685_SetDuty(&hi2c1, rpwm_ch, pwm_duty);
            PCA9685_SetDuty(&hi2c1, lpwm_ch, 0);
            debug_pwm[axis_idx] = pwm_duty;
            break;

        case MOTOR_REVERSE:
            PCA9685_SetDuty(&hi2c1, rpwm_ch, 0);
            PCA9685_SetDuty(&hi2c1, lpwm_ch, pwm_duty);
            debug_pwm[axis_idx] = pwm_duty;
            break;

        case MOTOR_BRAKE:
            PCA9685_SetDuty(&hi2c1, rpwm_ch, 4095);
            PCA9685_SetDuty(&hi2c1, lpwm_ch, 4095);
            debug_pwm[axis_idx] = 4095;
            break;

        case MOTOR_FREEWHEEL:
        default:
            PCA9685_SetDuty(&hi2c1, rpwm_ch, 0);
            PCA9685_SetDuty(&hi2c1, lpwm_ch, 0);
            debug_pwm[axis_idx] = 0;
            break;
    }
}

/**
  * @brief  Safely reads asynchronous LPTIM counter register (STM32H7 requires two matching consecutive reads)
  */
static uint16_t Read_LPTIM_Count_Safe(LPTIM_HandleTypeDef *hlptim) {
    uint16_t c1 = (uint16_t)hlptim->Instance->CNT;
    uint16_t c2 = (uint16_t)hlptim->Instance->CNT;
    uint8_t retries = 0;
    while (c1 != c2 && retries < 8) {
        c1 = c2;
        c2 = (uint16_t)hlptim->Instance->CNT;
        retries++;
    }
    return c2;
}

/**
  * @brief  Reads all 8 hardware encoder timers and calculates real-time cable lengths
  */
void Read_All_Encoders(void) {
    static uint16_t last_count[8] = {0};
    static uint32_t last_calc_time = 0;
    uint32_t now = HAL_GetTick();
    float dt = (float)(now - last_calc_time) * 0.001f;
    if (dt <= 0.001f) dt = 0.010f;
    last_calc_time = now;

    // Read hardware counter registers (double-read synchronization on asynchronous LPTIM1/LPTIM2)
    uint16_t current_count[8];
    current_count[0] = (uint16_t)htim2.Instance->CNT;
    current_count[1] = (uint16_t)htim5.Instance->CNT;
    current_count[2] = (uint16_t)htim1.Instance->CNT;
    current_count[3] = (uint16_t)htim3.Instance->CNT;
    current_count[4] = (uint16_t)htim4.Instance->CNT;
    current_count[5] = (uint16_t)htim8.Instance->CNT;
    current_count[6] = Read_LPTIM_Count_Safe(&hlptim1);
    current_count[7] = Read_LPTIM_Count_Safe(&hlptim2);

    for (uint8_t i = 0; i < 8; i++) {
        int16_t delta = (int16_t)(current_count[i] - last_count[i]);
        last_count[i] = current_count[i];
        // Reject impossible single-step hardware counter glitches (>80 ticks in 10ms = >520 mm/s vs 24 mm/s motor speed)
        if (delta > 80 || delta < -80) {
            delta = 0;
        }
        absolute_positions[i] += delta;

        // Real-Time Feedback Equation: L_i(t) = L_0,i + Delta_L_i
        // Top encoders (+1.0): +ticks = spooled out (longer), -ticks = pulled in (shorter)
        // Bot encoders (-1.0): -ticks = spooled out (longer), +ticks = pulled in (shorter)
        // ENCODER_SCALE_MAP compensates LPTIM (M7,M8) having 2x resolution vs TIM's 4x
        float delta_disp_mm = (float)absolute_positions[i] * MM_PER_TICK * ENCODER_SCALE_MAP[i] * ENCODER_POLARITY_MAP[i];
        current_length_mm[i] = BASE_LENGTH_MM[i] + delta_disp_mm;

        // Angular velocity in rad/s: (delta / effective_CPR) * 2*pi / dt
        float effective_cpr = 2400.0f / ENCODER_SCALE_MAP[i];  // LPTIM: 1200, TIM: 2400
        float delta_revs = (float)delta / effective_cpr;
        motor_vel_rads[i] = (delta_revs * 2.0f * 3.141592653589793f) / dt;
    }
}

/**
  * @brief  Closed-loop PID/Proportional cable length tracking controller
  */
void ClosedLoop_Control_Step(void) {
    if (system_control_mode == 0xFF) {
        // ESTOP: Freewheel all motors immediately
        for (uint8_t i = 0; i < 8; i++) {
            Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
        }
        return;
    }

    if (system_control_mode != 0x01 && system_control_mode != 0x02) {
        // IDLE or Manual Mode: Do not override live expressions / bench tests
        return;
    }

    // Safety Watchdog: If no packets received for > 500ms during active control
    if (HAL_GetTick() - last_packet_time_ms > 500) {
        for (uint8_t i = 0; i < 8; i++) {
            Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
        }
        system_control_mode = 0x00; // Drop back to IDLE
        serial_active = false;
        return;
    }

    // 8-Axis Closed-Loop Cable Length Tracking
    for (uint8_t i = 0; i < 8; i++) {
        float max_phys_mm = 315.0f;
        // Length error: Target Length - Current Real-Time Length
        float error_mm = target_length_mm[i] - current_length_mm[i];
        float abs_error = fabsf(error_mm);

        // Safety envelope guard: never pull if encoder reading has run away beyond physical frame bounds
        if (abs_error < DEADBAND_MM || (error_mm < 0.0f && (current_length_mm[i] > max_phys_mm || current_length_mm[i] < 105.0f))) {
            // Error is within tolerance deadband or blocked by hardware envelope guard
            Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
        } else {
            // Proportional PWM drive calculation
            uint32_t duty = (uint32_t)(MIN_PWM_DUTY + (KP_LENGTH * abs_error));
            if (duty > MAX_PWM_DUTY) duty = MAX_PWM_DUTY;

            // Direction Logic:
            // error_mm < 0: Current length is too long -> Pull cable inside (Retract / MOTOR_DIR_PULL_INSIDE)
            // error_mm > 0: Current length is too short -> Spool cable out (Extend / MOTOR_DIR_SPOOL_OUT)
            if (error_mm < 0.0f) {
                Motor_SetDrive(i, MOTOR_DIR_PULL_INSIDE, (uint16_t)duty);
            } else {
                Motor_SetDrive(i, MOTOR_DIR_SPOOL_OUT, (uint16_t)duty);
            }
        }
    }
}

/**
  * @brief  Fast, standalone float parser for embedded platforms without newlib-nano float scanf
  */
static float Parse_Next_Float(const char **p_str) {
    const char *p = *p_str;
    while (*p == ' ' || *p == '\t') p++;
    float sign = 1.0f;
    if (*p == '-') { sign = -1.0f; p++; }
    else if (*p == '+') { p++; }
    float val = 0.0f;
    while (*p >= '0' && *p <= '9') {
        val = val * 10.0f + (float)(*p - '0');
        p++;
    }
    if (*p == '.') {
        p++;
        float factor = 0.1f;
        while (*p >= '0' && *p <= '9') {
            val += (float)(*p - '0') * factor;
            factor *= 0.1f;
            p++;
        }
    }
    *p_str = p;
    return sign * val;
}

static int Parse_CSV_Floats(const char *str, float *out, int max_count) {
    int count = 0;
    const char *p = str;
    while (*p && count < max_count) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        const char *prev = p;
        out[count++] = Parse_Next_Float(&p);
        if (p == prev) break;
    }
    return count;
}

/**
  * @brief  Directly polls hardware UART3 FIFO and automatically clears error flags
  */
void UART_Poll_Direct(void) {
    if (huart3.Instance == NULL) return;

    // Auto-clear Overrun, Noise, Framing errors immediately
    if (__HAL_UART_GET_FLAG(&huart3, UART_FLAG_ORE)) {
        __HAL_UART_CLEAR_OREFLAG(&huart3);
    }
    if (__HAL_UART_GET_FLAG(&huart3, UART_FLAG_NE)) {
        __HAL_UART_CLEAR_NEFLAG(&huart3);
    }
    if (__HAL_UART_GET_FLAG(&huart3, UART_FLAG_FE)) {
        __HAL_UART_CLEAR_FEFLAG(&huart3);
    }

    // Read all available bytes directly from hardware RDR FIFO
    while (__HAL_UART_GET_FLAG(&huart3, UART_FLAG_RXNE) || __HAL_UART_GET_FLAG(&huart3, UART_FLAG_RXFNE)) {
        uint8_t b = (uint8_t)(huart3.Instance->RDR & 0xFF);
        uint16_t next_head = (rx_head + 1) % RX_RING_BUFFER_SIZE;
        if (next_head != rx_tail) {
            rx_ring_buf[rx_head] = b;
            rx_head = next_head;
        }
    }
}

/**
  * @brief  Processes incoming serial data from ring buffer (Binary & Text CSV)
  */
void UART_Process_Incoming(void) {
    // 1. Drain hardware FIFO directly into ring buffer
    UART_Poll_Direct();

    uint16_t available = (rx_head >= rx_tail) ? (rx_head - rx_tail) : (RX_RING_BUFFER_SIZE - rx_tail + rx_head);
    if (available == 0) return;

    // Check for Binary Command Packet (39 bytes total, starting with 0xABCD)
    if (available >= 39) {
        uint8_t b0 = rx_ring_buf[rx_tail];
        uint8_t b1 = rx_ring_buf[(rx_tail + 1) % RX_RING_BUFFER_SIZE];
        if (b0 == 0xCD && b1 == 0xAB) {
            uint8_t packet_buf[39];
            for (uint16_t i = 0; i < 39; i++) {
                packet_buf[i] = rx_ring_buf[(rx_tail + i) % RX_RING_BUFFER_SIZE];
            }

            // Verify CRC-16
            uint16_t calculated_crc = Calculate_CRC16(packet_buf, 37);
            uint16_t received_crc = (uint16_t)packet_buf[37] | ((uint16_t)packet_buf[38] << 8);

            if (calculated_crc == received_crc) {
                BinaryCmdPacket_t *cmd = (BinaryCmdPacket_t*)packet_buf;
                system_control_mode = cmd->control_mode;
                last_packet_time_ms = HAL_GetTick();
                serial_active = true;
                host_uses_binary = true;
                rx_packet_count++;

                if (cmd->control_mode == 0x01 || cmd->control_mode == 0x02) {
                    for (uint8_t i = 0; i < 8; i++) {
                        target_tension_n[i] = cmd->tensions[i];
                        // Convert tension to target spool length via cable elasticity:
                        // L_target = L_base - (T / k_cable)
                        target_length_mm[i] = BASE_LENGTH_MM[i] - (cmd->tensions[i] / CABLE_STIFFNESS_K);
                    }
                }

                // Consume packet
                rx_tail = (rx_tail + 39) % RX_RING_BUFFER_SIZE;
                return;
            }
        }
    }

    // Check for Text CSV Line ending in '\n' or '\r'
    uint16_t newline_idx = 0xFFFF;
    for (uint16_t i = 0; i < available; i++) {
        uint8_t c = rx_ring_buf[(rx_tail + i) % RX_RING_BUFFER_SIZE];
        if (c == '\n' || c == '\r') {
            newline_idx = i;
            break;
        }
    }

    if (newline_idx != 0xFFFF) {
        char line_buf[128];
        uint16_t len = (newline_idx < 127) ? newline_idx : 127;
        for (uint16_t i = 0; i < len; i++) {
            line_buf[i] = (char)rx_ring_buf[(rx_tail + i) % RX_RING_BUFFER_SIZE];
        }
        line_buf[len] = '\0';

        // Advance tail past the newline
        rx_tail = (rx_tail + newline_idx + 1) % RX_RING_BUFFER_SIZE;

        if (len > 0) {
            if (strncmp(line_buf, "SCAN", 4) == 0) {
                Scan_I2C_Bus();
                return;
            } else if (strncmp(line_buf, "TEST", 4) == 0) {
                Run_Motor_Diagnostic_Pulse();
                return;
            } else if (strncmp(line_buf, "STOP", 4) == 0) {
                for (uint8_t i = 0; i < 8; i++) Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
                system_control_mode = 0x00;
                char msg[] = "[CMD] All motors STOPPED (Freewheel).\r\n";
                HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 50);
                return;
            } else if (line_buf[0] == '?' || strncmp(line_buf, "STATUS", 6) == 0) {
                char msg[256];
                snprintf(msg, sizeof(msg), "[STATUS] RxPkts: %lu | Last_I2C: %d | Mode: 0x%02X | PWM: [%u,%u,%u,%u,%u,%u,%u,%u]\r\n",
                         (unsigned long)rx_packet_count, (int)last_i2c_status, (unsigned int)system_control_mode,
                         debug_pwm[0], debug_pwm[1], debug_pwm[2], debug_pwm[3],
                         debug_pwm[4], debug_pwm[5], debug_pwm[6], debug_pwm[7]);
                HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 100);
                return;
            } else if (line_buf[0] == 'M' && line_buf[1] >= '1' && line_buf[1] <= '8' && line_buf[2] == ':') {
                uint8_t m_idx = line_buf[1] - '1';
                MotorDir_t dir = MOTOR_DIR_PULL_INSIDE;
                int duty_val = 0;
                if ((line_buf[3] == 'F' || line_buf[3] == 'f') && line_buf[4] == ':') {
                    dir = MOTOR_DIR_PULL_INSIDE;
                    duty_val = atoi(line_buf + 5);
                } else if ((line_buf[3] == 'R' || line_buf[3] == 'r') && line_buf[4] == ':') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 5);
                } else if (line_buf[3] == '-') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 4);
                } else {
                    duty_val = atoi(line_buf + 3);
                    if (duty_val < 0) {
                        dir = MOTOR_DIR_SPOOL_OUT;
                        duty_val = -duty_val;
                    }
                }
                if (duty_val < 0) duty_val = 0;
                if (duty_val > 4095) duty_val = 4095;
                Motor_SetDrive(m_idx, (duty_val > 0) ? dir : MOTOR_FREEWHEEL, (uint16_t)duty_val);
                char msg[64];
                snprintf(msg, sizeof(msg), "[CMD] Motor %d set to %s (duty %d)\r\n",
                         m_idx + 1, (duty_val == 0) ? "FREEWHEEL" : (dir == MOTOR_DIR_PULL_INSIDE ? "PULL_INSIDE" : "SPOOL_OUT"), duty_val);
                HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 50);
                return;
            } else if (strncmp(line_buf, "MALL:", 5) == 0) {
                MotorDir_t dir = MOTOR_DIR_PULL_INSIDE;
                int duty_val = 0;
                if ((line_buf[5] == 'F' || line_buf[5] == 'f') && line_buf[6] == ':') {
                    dir = MOTOR_DIR_PULL_INSIDE;
                    duty_val = atoi(line_buf + 7);
                } else if ((line_buf[5] == 'R' || line_buf[5] == 'r') && line_buf[6] == ':') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 7);
                } else if (line_buf[5] == '-') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 6);
                } else {
                    duty_val = atoi(line_buf + 5);
                }
                if (duty_val < 0) duty_val = 0;
                if (duty_val > 4095) duty_val = 4095;
                for (uint8_t i = 0; i < 8; i++) {
                    Motor_SetDrive(i, (duty_val > 0) ? dir : MOTOR_FREEWHEEL, (uint16_t)duty_val);
                }
                char msg[64];
                snprintf(msg, sizeof(msg), "[CMD] ALL Motors set to %s (duty %d)\r\n",
                         (duty_val == 0) ? "FREEWHEEL" : (dir == MOTOR_DIR_PULL_INSIDE ? "PULL_INSIDE" : "SPOOL_OUT"), duty_val);
                HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 50);
                return;
            } else if (strncmp(line_buf, "MUPPER:", 7) == 0) {
                MotorDir_t dir = MOTOR_DIR_PULL_INSIDE;
                int duty_val = 0;
                if ((line_buf[7] == 'F' || line_buf[7] == 'f') && line_buf[8] == ':') {
                    dir = MOTOR_DIR_PULL_INSIDE;
                    duty_val = atoi(line_buf + 9);
                } else if ((line_buf[7] == 'R' || line_buf[7] == 'r') && line_buf[8] == ':') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 9);
                } else if (line_buf[7] == '-') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 8);
                } else {
                    duty_val = atoi(line_buf + 7);
                }
                if (duty_val < 0) duty_val = 0;
                if (duty_val > 4095) duty_val = 4095;
                const uint8_t upper_motors[4] = {0, 1, 4, 5}; // M1, M2, M5, M6 (+Z top anchors)
                for (uint8_t k = 0; k < 4; k++) {
                    Motor_SetDrive(upper_motors[k], (duty_val > 0) ? dir : MOTOR_FREEWHEEL, (uint16_t)duty_val);
                }
                char msg[64];
                snprintf(msg, sizeof(msg), "[CMD] UPPER Motors (1,2,5,6) set to %s (duty %d)\r\n",
                         (duty_val == 0) ? "FREEWHEEL" : (dir == MOTOR_DIR_PULL_INSIDE ? "PULL_INSIDE" : "SPOOL_OUT"), duty_val);
                HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 50);
                return;
            } else if (strncmp(line_buf, "MLOWER:", 7) == 0) {
                MotorDir_t dir = MOTOR_DIR_PULL_INSIDE;
                int duty_val = 0;
                if ((line_buf[7] == 'F' || line_buf[7] == 'f') && line_buf[8] == ':') {
                    dir = MOTOR_DIR_PULL_INSIDE;
                    duty_val = atoi(line_buf + 9);
                } else if ((line_buf[7] == 'R' || line_buf[7] == 'r') && line_buf[8] == ':') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 9);
                } else if (line_buf[7] == '-') {
                    dir = MOTOR_DIR_SPOOL_OUT;
                    duty_val = atoi(line_buf + 8);
                } else {
                    duty_val = atoi(line_buf + 7);
                }
                if (duty_val < 0) duty_val = 0;
                if (duty_val > 4095) duty_val = 4095;
                const uint8_t lower_motors[4] = {2, 3, 6, 7}; // M3, M4, M7, M8 (-Z bottom anchors)
                for (uint8_t k = 0; k < 4; k++) {
                    Motor_SetDrive(lower_motors[k], (duty_val > 0) ? dir : MOTOR_FREEWHEEL, (uint16_t)duty_val);
                }
                char msg[64];
                snprintf(msg, sizeof(msg), "[CMD] LOWER Motors (3,4,7,8) set to %s (duty %d)\r\n",
                         (duty_val == 0) ? "FREEWHEEL" : (dir == MOTOR_DIR_PULL_INSIDE ? "PULL_INSIDE" : "SPOOL_OUT"), duty_val);
                HAL_UART_Transmit(&huart3, (uint8_t*)msg, strlen(msg), 50);
                return;
            } else if (line_buf[0] == 'L' && line_buf[1] == ':') {
                // Length CSV: "L:L0,L1,L2,L3,L4,L5,L6,L7"
                float l[8];
                int matched = Parse_CSV_Floats(line_buf + 2, l, 8);
                if (matched == 8) {
                    for (uint8_t i = 0; i < 8; i++) {
                        target_length_mm[i] = l[i];
                    }
                    system_control_mode = 0x01;
                    last_packet_time_ms = HAL_GetTick();
                    serial_active = true;
                    host_uses_binary = false;
                    rx_packet_count++;
                }
            } else {
                // Tension CSV: "T0,T1,T2,T3,T4,T5,T6,T7" or "T:..."
                const char *p_t = (line_buf[0] == 'T' && line_buf[1] == ':') ? (line_buf + 2) : line_buf;
                float t[8];
                int matched = Parse_CSV_Floats(p_t, t, 8);
                if (matched == 8) {
                    for (uint8_t i = 0; i < 8; i++) {
                        target_tension_n[i] = t[i];
                        target_length_mm[i] = BASE_LENGTH_MM[i] - (t[i] / CABLE_STIFFNESS_K);
                    }
                    system_control_mode = 0x01;
                    last_packet_time_ms = HAL_GetTick();
                    serial_active = true;
                    host_uses_binary = false;
                    rx_packet_count++;
                }
            }
        }
        return;
    }

    // Discard single stale byte if buffer is becoming full without valid header/delimiter
    if (available > (RX_RING_BUFFER_SIZE - 32)) {
        rx_tail = (rx_tail + 1) % RX_RING_BUFFER_SIZE;
    }
}

/**
  * @brief  Transmits Telemetry to Host PC at 100 Hz
  */
void Send_Telemetry_Packet(void) {
    static uint32_t last_tx_time = 0;
    uint32_t now = HAL_GetTick();
    if (now - last_tx_time < 10) return; // 100 Hz rate
    last_tx_time = now;

    if (host_uses_binary) {
        // Construct Binary Telemetry Packet
        BinaryTlmPacket_t tlm;
        tlm.header = 0xDCBA;
        tlm.msg_type = 0x10;
        tlm.seq_num = tlm_seq_counter++;
        tlm.timestamp_ms = now;
        tlm.sys_status = (uint32_t)system_control_mode;
        if (serial_active) tlm.sys_status |= 0x100;

        for (uint8_t i = 0; i < 8; i++) {
            tlm.encoder_ticks[i] = absolute_positions[i];
            tlm.encoder_vel[i] = motor_vel_rads[i];
        }
        tlm.crc16 = Calculate_CRC16((uint8_t*)&tlm, sizeof(BinaryTlmPacket_t) - 2);

        // Transmit binary packet
        HAL_UART_Transmit(&huart3, (uint8_t*)&tlm, sizeof(BinaryTlmPacket_t), 10);
    } else {
        // Transmit clean ASCII CSV line
        char csv_buf[128];
        int len = snprintf(csv_buf, sizeof(csv_buf), "%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld\r\n",
                           (long)absolute_positions[0], (long)absolute_positions[1],
                           (long)absolute_positions[2], (long)absolute_positions[3],
                           (long)absolute_positions[4], (long)absolute_positions[5],
                           (long)absolute_positions[6], (long)absolute_positions[7]);
        if (len > 0) {
            HAL_UART_Transmit(&huart3, (uint8_t*)csv_buf, (uint16_t)len, 10);
        }
    }
}

/**
  * @brief  UART RX Complete Interrupt Callback
  */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart) {
    if (huart->Instance == USART3) {
        uint16_t next_head = (rx_head + 1) % RX_RING_BUFFER_SIZE;
        if (next_head != rx_tail) {
            rx_ring_buf[rx_head] = rx_byte;
            rx_head = next_head;
        }
        HAL_UART_Receive_IT(&huart3, &rx_byte, 1);
    }
}

/**
  * @brief  UART Error Callback
  */
void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart) {
    if (huart->Instance == USART3) {
        __HAL_UART_CLEAR_OREFLAG(huart);
        __HAL_UART_CLEAR_NEFLAG(huart);
        __HAL_UART_CLEAR_FEFLAG(huart);
        HAL_UART_Receive_IT(&huart3, &rx_byte, 1);
    }
}

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MPU Configuration--------------------------------------------------------*/
  MPU_Config();

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_LPTIM1_Init();
  MX_LPTIM2_Init();
  MX_TIM1_Init();
  MX_TIM2_Init();
  MX_TIM3_Init();
  MX_TIM4_Init();
  MX_TIM5_Init();
  MX_TIM8_Init();
  MX_TIM13_Init();
  MX_TIM14_Init();
  MX_TIM16_Init();
  MX_TIM17_Init();
  MX_I2C1_Init();
  MX_USART3_UART_Init();

  /* USER CODE BEGIN 2 */
  // 1. Send Boot Diagnostic Banner over UART
  char boot_msg[] = "\r\n========================================\r\n"
                    "   CDPR 8-AXIS MOTOR CONTROLLER ONLINE\r\n"
                    "========================================\r\n";
  HAL_UART_Transmit(&huart3, (uint8_t*)boot_msg, strlen(boot_msg), 100);

  // 2. Initialize PCA9685 at 200 Hz PWM (Sweet spot for BTS7960)
  PCA9685_Init(&hi2c1, 200);

  // 3. Ensure all motors start in safe Freewheel (0 Duty)
  for (uint8_t i = 0; i < 8; i++) {
      Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
  }

  // 4. Start Standard Hardware Encoders
  HAL_TIM_Encoder_Start(&htim1, TIM_CHANNEL_ALL);
  HAL_TIM_Encoder_Start(&htim2, TIM_CHANNEL_ALL);
  HAL_TIM_Encoder_Start(&htim3, TIM_CHANNEL_ALL);
  HAL_TIM_Encoder_Start(&htim4, TIM_CHANNEL_ALL);
  HAL_TIM_Encoder_Start(&htim5, TIM_CHANNEL_ALL);
  HAL_TIM_Encoder_Start(&htim8, TIM_CHANNEL_ALL);

  // 5. Start Low Power Timer Encoders
  HAL_LPTIM_Encoder_Start(&hlptim1, 0xFFFF);
  HAL_LPTIM_Encoder_Start(&hlptim2, 0xFFFF);

  // 6. Start UART Interrupt Reception
  HAL_UART_Receive_IT(&huart3, &rx_byte, 1);

  // 7. Automatic I2C Bus Scan at Startup
  Scan_I2C_Bus();

  // 8. Boot Motor Pulse Test
  if (TEST_AXIS != -1) {
      Run_Motor_Diagnostic_Pulse();
  }
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */

    // Variables to track manual changes in Live Expressions
    int8_t last_selected_motor = -2;
    uint16_t last_motor_speed = 0;

    while (1)
    {
        // 1. Read all hardware encoders and compute real-time lengths
        Read_All_Encoders();

        // 2. Process incoming serial commands from Host PC
        UART_Process_Incoming();

        // 3. Closed-Loop Tracking or Manual Live Expressions fallback
        if (serial_active && (system_control_mode == 0x01 || system_control_mode == 0x02 || system_control_mode == 0xFF))
        {
            ClosedLoop_Control_Step();
        }
        else
        {
            // Offline / Bench Manual Test Controls via Live Expressions
            if (selected_motor != last_selected_motor || motor_speed != last_motor_speed)
            {
                if (selected_motor == 99)
                {
                    for (uint8_t i = 0; i < 8; i++) {
                        Motor_SetDrive(i, MOTOR_FORWARD, motor_speed);
                    }
                }
                else if (selected_motor >= 0 && selected_motor <= 7)
                {
                    for (uint8_t i = 0; i < 8; i++) {
                        if (i != selected_motor) {
                            Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
                        }
                    }
                    Motor_SetDrive((uint8_t)selected_motor, MOTOR_FORWARD, motor_speed);
                }
                else
                {
                    for (uint8_t i = 0; i < 8; i++) {
                        Motor_SetDrive(i, MOTOR_FREEWHEEL, 0);
                    }
                }

                last_selected_motor = selected_motor;
                last_motor_speed = motor_speed;
            }
        }

        // 4. Send Telemetry feedback to Host PC
        Send_Telemetry_Packet();

        HAL_Delay(10);
    /* USER CODE END WHILE */
    }
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /*AXI clock gating */
  RCC->CKGAENR = 0xE003FFFF;

  /** Supply configuration update enable
  */
  HAL_PWREx_ConfigSupply(PWR_DIRECT_SMPS_SUPPLY);

  /** Configure the main internal regulator output voltage
  */
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE3);

  while(!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_DIV1;
  RCC_OscInitStruct.HSICalibrationValue = 64;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_NONE;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2
                              |RCC_CLOCKTYPE_D3PCLK1|RCC_CLOCKTYPE_D1PCLK1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;
  RCC_ClkInitStruct.SYSCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV1;
  RCC_ClkInitStruct.APB3CLKDivider = RCC_APB3_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV1;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief I2C1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2C1_Init(void)
{

  /* USER CODE BEGIN I2C1_Init 0 */
  /* Enable GPIOB & I2C1 clocks and configure PB8 (SCL), PB9 (SDA) */
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_I2C1_CLK_ENABLE();

  GPIO_InitTypeDef GPIO_InitStruct = {0};
  GPIO_InitStruct.Pin = GPIO_PIN_8 | GPIO_PIN_9;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_OD;
  GPIO_InitStruct.Pull = GPIO_PULLUP;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
  GPIO_InitStruct.Alternate = GPIO_AF4_I2C1;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);
  /* USER CODE END I2C1_Init 0 */

  /* USER CODE BEGIN I2C1_Init 1 */

  /* USER CODE END I2C1_Init 1 */
  hi2c1.Instance = I2C1;
  hi2c1.Init.Timing = 0x00300F38;
  hi2c1.Init.OwnAddress1 = 0;
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
  hi2c1.Init.OwnAddress2 = 0;
  hi2c1.Init.OwnAddress2Masks = I2C_OA2_NOMASK;
  hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
  hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK)
  {
    Error_Handler();
  }

  /** Configure Analogue filter
  */
  if (HAL_I2CEx_ConfigAnalogFilter(&hi2c1, I2C_ANALOGFILTER_ENABLE) != HAL_OK)
  {
    Error_Handler();
  }

  /** Configure Digital filter
  */
  if (HAL_I2CEx_ConfigDigitalFilter(&hi2c1, 0) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2C1_Init 2 */

  /* USER CODE END I2C1_Init 2 */

}

/**
  * @brief LPTIM1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_LPTIM1_Init(void)
{

  /* USER CODE BEGIN LPTIM1_Init 0 */

  /* USER CODE END LPTIM1_Init 0 */

  /* USER CODE BEGIN LPTIM1_Init 1 */

  /* USER CODE END LPTIM1_Init 1 */
  hlptim1.Instance = LPTIM1;
  hlptim1.Init.Clock.Source = LPTIM_CLOCKSOURCE_APBCLOCK_LPOSC;
  hlptim1.Init.Clock.Prescaler = LPTIM_PRESCALER_DIV1;
  hlptim1.Init.UltraLowPowerClock.Polarity = LPTIM_CLOCKPOLARITY_RISING_FALLING;
  hlptim1.Init.UltraLowPowerClock.SampleTime = LPTIM_CLOCKSAMPLETIME_DIRECTTRANSITION;
  hlptim1.Init.Trigger.Source = LPTIM_TRIGSOURCE_SOFTWARE;
  hlptim1.Init.OutputPolarity = LPTIM_OUTPUTPOLARITY_HIGH;
  hlptim1.Init.UpdateMode = LPTIM_UPDATE_IMMEDIATE;
  hlptim1.Init.CounterSource = LPTIM_COUNTERSOURCE_EXTERNAL;
  hlptim1.Init.Input1Source = LPTIM_INPUT1SOURCE_GPIO;
  hlptim1.Init.Input2Source = LPTIM_INPUT2SOURCE_GPIO;
  if (HAL_LPTIM_Init(&hlptim1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN LPTIM1_Init 2 */

  /* USER CODE END LPTIM1_Init 2 */

}

/**
  * @brief LPTIM2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_LPTIM2_Init(void)
{

  /* USER CODE BEGIN LPTIM2_Init 0 */

  /* USER CODE END LPTIM2_Init 0 */

  /* USER CODE BEGIN LPTIM2_Init 1 */

  /* USER CODE END LPTIM2_Init 1 */
  hlptim2.Instance = LPTIM2;
  hlptim2.Init.Clock.Source = LPTIM_CLOCKSOURCE_APBCLOCK_LPOSC;
  hlptim2.Init.Clock.Prescaler = LPTIM_PRESCALER_DIV1;
  hlptim2.Init.UltraLowPowerClock.Polarity = LPTIM_CLOCKPOLARITY_RISING_FALLING;
  hlptim2.Init.UltraLowPowerClock.SampleTime = LPTIM_CLOCKSAMPLETIME_DIRECTTRANSITION;
  hlptim2.Init.Trigger.Source = LPTIM_TRIGSOURCE_SOFTWARE;
  hlptim2.Init.OutputPolarity = LPTIM_OUTPUTPOLARITY_HIGH;
  hlptim2.Init.UpdateMode = LPTIM_UPDATE_IMMEDIATE;
  hlptim2.Init.CounterSource = LPTIM_COUNTERSOURCE_EXTERNAL;
  hlptim2.Init.Input1Source = LPTIM_INPUT1SOURCE_GPIO;
  hlptim2.Init.Input2Source = LPTIM_INPUT2SOURCE_GPIO;
  if (HAL_LPTIM_Init(&hlptim2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN LPTIM2_Init 2 */

  /* USER CODE END LPTIM2_Init 2 */

}

/**
  * @brief TIM1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM1_Init(void)
{

  /* USER CODE BEGIN TIM1_Init 0 */

  /* USER CODE END TIM1_Init 0 */

  TIM_Encoder_InitTypeDef sConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  /* USER CODE BEGIN TIM1_Init 1 */

  /* USER CODE END TIM1_Init 1 */
  htim1.Instance = TIM1;
  htim1.Init.Prescaler = 0;
  htim1.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim1.Init.Period = 65535;
  htim1.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim1.Init.RepetitionCounter = 0;
  htim1.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  sConfig.EncoderMode = TIM_ENCODERMODE_TI12;
  sConfig.IC1Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC1Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC1Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC1Filter = 0;
  sConfig.IC2Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC2Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC2Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC2Filter = 0;
  if (HAL_TIM_Encoder_Init(&htim1, &sConfig) != HAL_OK)
  {
    Error_Handler();
  }
  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterOutputTrigger2 = TIM_TRGO2_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim1, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM1_Init 2 */

  /* USER CODE END TIM1_Init 2 */

}

/**
  * @brief TIM2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM2_Init(void)
{

  /* USER CODE BEGIN TIM2_Init 0 */

  /* USER CODE END TIM2_Init 0 */

  TIM_Encoder_InitTypeDef sConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  /* USER CODE BEGIN TIM2_Init 1 */

  /* USER CODE END TIM2_Init 1 */
  htim2.Instance = TIM2;
  htim2.Init.Prescaler = 0;
  htim2.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim2.Init.Period = 4294967295;
  htim2.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim2.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  sConfig.EncoderMode = TIM_ENCODERMODE_TI12;
  sConfig.IC1Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC1Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC1Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC1Filter = 0;
  sConfig.IC2Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC2Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC2Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC2Filter = 0;
  if (HAL_TIM_Encoder_Init(&htim2, &sConfig) != HAL_OK)
  {
    Error_Handler();
  }
  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim2, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM2_Init 2 */

  /* USER CODE END TIM2_Init 2 */

}

/**
  * @brief TIM3 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM3_Init(void)
{

  /* USER CODE BEGIN TIM3_Init 0 */

  /* USER CODE END TIM3_Init 0 */

  TIM_Encoder_InitTypeDef sConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  /* USER CODE BEGIN TIM3_Init 1 */

  /* USER CODE END TIM3_Init 1 */
  htim3.Instance = TIM3;
  htim3.Init.Prescaler = 0;
  htim3.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim3.Init.Period = 65535;
  htim3.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim3.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  sConfig.EncoderMode = TIM_ENCODERMODE_TI12;
  sConfig.IC1Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC1Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC1Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC1Filter = 0;
  sConfig.IC2Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC2Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC2Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC2Filter = 0;
  if (HAL_TIM_Encoder_Init(&htim3, &sConfig) != HAL_OK)
  {
    Error_Handler();
  }
  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim3, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM3_Init 2 */

  /* USER CODE END TIM3_Init 2 */

}

/**
  * @brief TIM4 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM4_Init(void)
{

  /* USER CODE BEGIN TIM4_Init 0 */

  /* USER CODE END TIM4_Init 0 */

  TIM_Encoder_InitTypeDef sConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  /* USER CODE BEGIN TIM4_Init 1 */

  /* USER CODE END TIM4_Init 1 */
  htim4.Instance = TIM4;
  htim4.Init.Prescaler = 0;
  htim4.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim4.Init.Period = 65535;
  htim4.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim4.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  sConfig.EncoderMode = TIM_ENCODERMODE_TI12;
  sConfig.IC1Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC1Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC1Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC1Filter = 0;
  sConfig.IC2Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC2Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC2Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC2Filter = 0;
  if (HAL_TIM_Encoder_Init(&htim4, &sConfig) != HAL_OK)
  {
    Error_Handler();
  }
  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim4, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM4_Init 2 */

  /* USER CODE END TIM4_Init 2 */

}

/**
  * @brief TIM5 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM5_Init(void)
{

  /* USER CODE BEGIN TIM5_Init 0 */

  /* USER CODE END TIM5_Init 0 */

  TIM_Encoder_InitTypeDef sConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  /* USER CODE BEGIN TIM5_Init 1 */

  /* USER CODE END TIM5_Init 1 */
  htim5.Instance = TIM5;
  htim5.Init.Prescaler = 0;
  htim5.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim5.Init.Period = 4294967295;
  htim5.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim5.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  sConfig.EncoderMode = TIM_ENCODERMODE_TI12;
  sConfig.IC1Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC1Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC1Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC1Filter = 0;
  sConfig.IC2Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC2Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC2Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC2Filter = 0;
  if (HAL_TIM_Encoder_Init(&htim5, &sConfig) != HAL_OK)
  {
    Error_Handler();
  }
  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim5, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM5_Init 2 */

  /* USER CODE END TIM5_Init 2 */

}

/**
  * @brief TIM8 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM8_Init(void)
{

  /* USER CODE BEGIN TIM8_Init 0 */

  /* USER CODE END TIM8_Init 0 */

  TIM_Encoder_InitTypeDef sConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  /* USER CODE BEGIN TIM8_Init 1 */

  /* USER CODE END TIM8_Init 1 */
  htim8.Instance = TIM8;
  htim8.Init.Prescaler = 0;
  htim8.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim8.Init.Period = 65535;
  htim8.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim8.Init.RepetitionCounter = 0;
  htim8.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  sConfig.EncoderMode = TIM_ENCODERMODE_TI12;
  sConfig.IC1Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC1Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC1Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC1Filter = 0;
  sConfig.IC2Polarity = TIM_ICPOLARITY_RISING;
  sConfig.IC2Selection = TIM_ICSELECTION_DIRECTTI;
  sConfig.IC2Prescaler = TIM_ICPSC_DIV1;
  sConfig.IC2Filter = 0;
  if (HAL_TIM_Encoder_Init(&htim8, &sConfig) != HAL_OK)
  {
    Error_Handler();
  }
  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterOutputTrigger2 = TIM_TRGO2_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim8, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM8_Init 2 */

  /* USER CODE END TIM8_Init 2 */

}

/**
  * @brief TIM13 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM13_Init(void)
{

  /* USER CODE BEGIN TIM13_Init 0 */

  /* USER CODE END TIM13_Init 0 */

  /* USER CODE BEGIN TIM13_Init 1 */

  /* USER CODE END TIM13_Init 1 */
  htim13.Instance = TIM13;
  htim13.Init.Prescaler = 6;
  htim13.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim13.Init.Period = 999;
  htim13.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim13.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  if (HAL_TIM_Base_Init(&htim13) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM13_Init 2 */

  /* USER CODE END TIM13_Init 2 */

}

/**
  * @brief TIM14 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM14_Init(void)
{

  /* USER CODE BEGIN TIM14_Init 0 */

  /* USER CODE END TIM14_Init 0 */

  /* USER CODE BEGIN TIM14_Init 1 */

  /* USER CODE END TIM14_Init 1 */
  htim14.Instance = TIM14;
  htim14.Init.Prescaler = 6;
  htim14.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim14.Init.Period = 999;
  htim14.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim14.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  if (HAL_TIM_Base_Init(&htim14) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM14_Init 2 */

  /* USER CODE END TIM14_Init 2 */

}

/**
  * @brief TIM16 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM16_Init(void)
{

  /* USER CODE BEGIN TIM16_Init 0 */

  /* USER CODE END TIM16_Init 0 */

  /* USER CODE BEGIN TIM16_Init 1 */

  /* USER CODE END TIM16_Init 1 */
  htim16.Instance = TIM16;
  htim16.Init.Prescaler = 6;
  htim16.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim16.Init.Period = 999;
  htim16.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim16.Init.RepetitionCounter = 0;
  htim16.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  if (HAL_TIM_Base_Init(&htim16) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM16_Init 2 */

  /* USER CODE END TIM16_Init 2 */

}

/**
  * @brief TIM17 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM17_Init(void)
{

  /* USER CODE BEGIN TIM17_Init 0 */

  /* USER CODE END TIM17_Init 0 */

  /* USER CODE BEGIN TIM17_Init 1 */

  /* USER CODE END TIM17_Init 1 */
  htim17.Instance = TIM17;
  htim17.Init.Prescaler = 6;
  htim17.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim17.Init.Period = 999;
  htim17.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim17.Init.RepetitionCounter = 0;
  htim17.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  if (HAL_TIM_Base_Init(&htim17) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM17_Init 2 */

  /* USER CODE END TIM17_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOE_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_GPIOD_CLK_ENABLE();
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOG_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(M7_LPWM_GPIO_Port, M7_LPWM_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pin : PE6 */
  GPIO_InitStruct.Pin = GPIO_PIN_6;
  GPIO_InitStruct.Mode = GPIO_MODE_IT_RISING;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);

  /*Configure GPIO pins : PA2 PA3 */
  GPIO_InitStruct.Pin = GPIO_PIN_2|GPIO_PIN_3;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  GPIO_InitStruct.Alternate = GPIO_AF4_TIM15;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /*Configure GPIO pins : PD8 (USART3 TX), PD9 (USART3 RX on Nucleo-144 ST-Link) */
  GPIO_InitStruct.Pin = GPIO_PIN_8 | GPIO_PIN_9;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_PULLUP;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
  GPIO_InitStruct.Alternate = GPIO_AF7_USART3;
  HAL_GPIO_Init(GPIOD, &GPIO_InitStruct);

  /*Configure GPIO pin : PB11 (USART3 RX Alternate) */
  GPIO_InitStruct.Pin = GPIO_PIN_11;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_PULLUP;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
  GPIO_InitStruct.Alternate = GPIO_AF7_USART3;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/**
  * @brief USART3 Initialization Function (ST-Link Virtual COM Port)
  * @param None
  * @retval None
  */
static void MX_USART3_UART_Init(void)
{

  /* USER CODE BEGIN USART3_Init 0 */

  /* USER CODE END USART3_Init 0 */

  __HAL_RCC_USART3_CLK_ENABLE();

  huart3.Instance = USART3;
  huart3.Init.BaudRate = 115200;
  huart3.Init.WordLength = UART_WORDLENGTH_8B;
  huart3.Init.StopBits = UART_STOPBITS_1;
  huart3.Init.Parity = UART_PARITY_NONE;
  huart3.Init.Mode = UART_MODE_TX_RX;
  huart3.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart3.Init.OverSampling = UART_OVERSAMPLING_16;
  huart3.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLED;
  huart3.Init.ClockPrescaler = UART_PRESCALER_DIV1;
  huart3.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
  if (HAL_UART_Init(&huart3) != HAL_OK)
  {
    Error_Handler();
  }

  /* USART3 interrupt Init */
  HAL_NVIC_SetPriority(USART3_IRQn, 0, 0);
  HAL_NVIC_EnableIRQ(USART3_IRQn);

  /* USER CODE BEGIN USART3_Init 2 */

  /* USER CODE END USART3_Init 2 */

}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

 /* MPU Configuration */

void MPU_Config(void)
{
  MPU_Region_InitTypeDef MPU_InitStruct = {0};

  /* Disables the MPU */
  HAL_MPU_Disable();

  /** Initializes and configures the Region and the memory to be protected
  */
  MPU_InitStruct.Enable = MPU_REGION_ENABLE;
  MPU_InitStruct.Number = MPU_REGION_NUMBER0;
  MPU_InitStruct.BaseAddress = 0x0;
  MPU_InitStruct.Size = MPU_REGION_SIZE_4GB;
  MPU_InitStruct.SubRegionDisable = 0x87;
  MPU_InitStruct.TypeExtField = MPU_TEX_LEVEL0;
  MPU_InitStruct.AccessPermission = MPU_REGION_NO_ACCESS;
  MPU_InitStruct.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
  MPU_InitStruct.IsShareable = MPU_ACCESS_SHAREABLE;
  MPU_InitStruct.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
  MPU_InitStruct.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;

  HAL_MPU_ConfigRegion(&MPU_InitStruct);
  /* Enables the MPU */
  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);

}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
