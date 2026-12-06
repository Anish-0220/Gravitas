# PROJECT MANIFEST: 8-AXIS CABLE-DRIVEN PARALLEL ROBOT (CDPR)

## 1. Physical Assembly Specification
- **Anchor-to-Anchor Frame Dimensions**: $320.0\text{ mm} \times 320.0\text{ mm} \times 320.0\text{ mm}$ ($S = 0.320\text{ m}$)
- **End-Effector Dimensions**: $180.0\text{ mm} \times 80.0\text{ mm} \times 78.0\text{ mm}$ Asymmetric Rectangular Prism ($s_x=90, s_y=40, s_z=39\text{ mm}$)
- **Cable Topology**: Straight-line non-crossed routing (avoids the Gravity-Yaw Turbine Paradox).

---

## 2. Hardware Architecture

```yaml
hardware_architecture:
  microcontroller:
    model: "STM32H7 (Nucleo-144)"
    core_clock_speed: "280 MHz"
  
  pwm_expander:
    model: "PCA9685 16-Channel 12-bit PWM Controller"
    interface: "I2C1 (SCL: PB8/PB6, SDA: PB9/PB7)"
    i2c_address: "0x40 (HAL 8-bit: 0x80)"
    pwm_frequency: "200 Hz"
    resolution: "12-bit (0..4095)"

  actuators:
    motors: "8x JGY370 DC Worm-Gear, 23 rpm"
    motor_drivers: "8x BTS7960 H-Bridge (Logic VCC: 5V, R_EN & L_EN bridged to +5V)"
    encoders: "600 PPR Quadrature (2,400 counts per rev via STM32 4X TI12 decoding)"
```

---

## 3. Electrical Topology

```yaml
electrical_topology:
  power_supply: "12V / 20A Variable Bench PSU"
  tuned_voltage: "13.34V (Provides extra punch to break worm-gear static friction)"
  pca9685_connections:
    vcc: "STM32 3.3V (Logic level compatibility)"
    v_plus: "+5V Logic Rail (Powers driver logic buffers)"
    gnd: "Central Star Ground"
    oe: "GND / Floating (Active Low)"
  grounding_schema: 
    type: "Single-Point Star Grounding"
    description: "PSU Ground, Nucleo Ground, PCA9685 Ground, and all 8 BTS7960 Logic/Power Grounds tie back to a single physical hub to eliminate floating ground EMI hallucinations."
```

---

## 4. Firmware Parameters

```yaml
firmware_parameters:
  pwm_frequency: "200 Hz (Optimal switching frequency for BTS7960 MOSFETs via PCA9685)"
  startup_protocol: "200-250ms Staggered Boot (Prevents massive 8-axis inrush current from folding back PSU)"
  control_loop_rate: "100 Hz (10ms HAL_Delay in main execution loop)"
  i2c_dispatcher: "Event-Driven (Transmits only on state changes to eliminate HAL_BUSY bus congestion)"
```

---

## 5. System Pin Mapping & Timer Allocation

```yaml
pca9685_channel_matrix:
  axis_0:
    label: "Motor 1"
    rpwm_channel: 1
    lpwm_channel: 0
    encoder_timer: "TIM1 (TI12 Quadrature)"

  axis_1:
    label: "Motor 2"
    rpwm_channel: 2
    lpwm_channel: 3
    encoder_timer: "TIM2 (TI12 Quadrature)"

  axis_2:
    label: "Motor 3"
    rpwm_channel: 6
    lpwm_channel: 7
    encoder_timer: "TIM3 (TI12 Quadrature)"

  axis_3:
    label: "Motor 4"
    rpwm_channel: 5
    lpwm_channel: 4
    encoder_timer: "TIM4 (TI12 Quadrature)"

  axis_4:
    label: "Motor 5"
    rpwm_channel: 9
    lpwm_channel: 8
    encoder_timer: "TIM5 (TI12 Quadrature)"

  axis_5:
    label: "Motor 6"
    rpwm_channel: 11
    lpwm_channel: 10
    encoder_timer: "TIM8 (TI12 Quadrature)"

  axis_6:
    label: "Motor 7"
    rpwm_channel: 13
    lpwm_channel: 12
    encoder_timer: "LPTIM1"
    encoder_pins: ["PG11", "PG12"] # 4.7k Pull-up resistors

  axis_7:
    label: "Motor 8"
    rpwm_channel: 15
    lpwm_channel: 14
    encoder_timer: "LPTIM2"
```

---

## 6. Axis Allocation Matrix Table

| Axis Index | Motor Label | Forward Pin (`RPWM`) | Reverse Pin (`LPWM`) | STM32 Encoder Timer | Encoder Interface Mode |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Motor 1 | **PCA9685 Ch 1** | **PCA9685 Ch 0** | `TIM1` | Hardware Quadrature Mode TI12 |
| **1** | Motor 2 | **PCA9685 Ch 2** | **PCA9685 Ch 3** | `TIM2` | Hardware Quadrature Mode TI12 |
| **2** | Motor 3 | **PCA9685 Ch 6** | **PCA9685 Ch 7** | `TIM3` | Hardware Quadrature Mode TI12 |
| **3** | Motor 4 | **PCA9685 Ch 5** | **PCA9685 Ch 4** | `TIM4` | Hardware Quadrature Mode TI12 |
| **4** | Motor 5 | **PCA9685 Ch 9** | **PCA9685 Ch 8** | `TIM5` | Hardware Quadrature Mode TI12 |
| **5** | Motor 6 | **PCA9685 Ch 11** | **PCA9685 Ch 10** | `TIM8` | Hardware Quadrature Mode TI12 |
| **6** | Motor 7 | **PCA9685 Ch 13** | **PCA9685 Ch 12** | `LPTIM1` | Low Power Timer (`PG11`/`PG12`) |
| **7** | Motor 8 | **PCA9685 Ch 15** | **PCA9685 Ch 14** | `LPTIM2` | Low Power Timer Encoder |
