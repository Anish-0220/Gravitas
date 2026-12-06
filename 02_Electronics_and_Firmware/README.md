# 02_Electronics_and_Firmware — STM32CubeIDE Project, Embedded Firmware & Electrical Design

This box contains the complete low-level embedded actuation firmware, STM32CubeMX/STM32CubeIDE project, wiring reference, and standalone motor/encoder bring-up sketches:

- **`stm32h7_cubeide_project/`** — Complete importable STM32CubeIDE project (`STM32H7A3ZI-Q`, Nucleo-144):
  - `config_3_f.ioc` — Full STM32CubeMX pinout, `280 MHz` clock tree, `I2C1` (PCA9685), `USART3` (`115200` baud UART), `TIM1`–`TIM5` & `TIM8` (`4x` quadrature encoder timers), and `LPTIM1`–`LPTIM2` (`2x` low-power encoder timers) configuration.
  - `Core/Src/main.c` — Synced with the latest production 100 Hz winch length-tracking firmware (`main_hw.c`, `279.04 mm` top / `138.92 mm` bottom rest lengths, `10.0 N/mm` springs).
  - `Drivers/`, `Core/Inc/`, `Core/Startup/`, and linker scripts (`STM32H7A3ZITXQ_FLASH.ld`, `RAM.ld`).
- **`stm32h7_firmware/main_hw.c`** — Standalone copy of the latest production 100 Hz STM32H7 main firmware source for quick inspection.
- **`HARDWARE_AND_PINOUT_MANIFEST.md`** — Complete physical rig specification, `13.34 V` power rail & single-point star-grounding topology, staggered boot sequence, `PCA9685` 16-channel PWM matrix, and STM32 timer/pin mapping.
- **`diagrams/bts7960_ibt2_wiring_pinout.png`** — BTS7960 (IBT-2) 43 A dual H-bridge wiring diagram and RPWM/LPWM drive truth table.
- **`benchtop_bringup_tests/`** — Standalone actuator & quadrature encoder benchtop validation sketches:
  - `arduino_encoder_test/encoder.ino` — Optical quadrature encoder pulse readout test.
  - `arduino_motor_run_test/motor_run.ino` — JGY370 + BTS7960 motor direction/PWM drive test.
  - `arduino_encoder_motor_test/encoder_motor.ino` — Coupled motor + encoder benchtop test.
  - `stm32_encoder_bringup/main.c` — Standalone STM32 multi-timer encoder bring-up firmware.
