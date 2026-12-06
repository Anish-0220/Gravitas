# 4-Stage 6-DOF Mission Profile Experiment Report

- **Source Log**: `flight_20261129_045645.csv`
- **Achieved Pose Source**: `Achieved (Hardware Encoder FK)`
- **Samples Analyzed**: `2909` (`59.99 s`)
- **Cable Tension Range**: `5.00 N` to `50.00 N` (bounds `[5, 45] N`)

## 6-DOF Expected vs Achieved Error Summary (with 3-Sigma Bounds)

| Axis | RMSE | MAE | 3-Sigma (99.73%) | Peak |
| :--- | ---: | ---: | ---: | ---: |
| X Position (mm) | 19.700 | 10.138 | 58.258 | 79.669 |
| Y Position (mm) | 19.302 | 10.384 | 57.886 | 69.789 |
| Z Position (mm) | 17.200 | 9.451 | 49.344 | 60.728 |
| 3D Euclidean (mm) | 32.504 | 19.767 | 77.408 | 89.672 |
| Roll (deg) | 33.661 | 32.241 | 29.014 | 48.697 |
| Pitch (deg) | 9.856 | 8.272 | 29.518 | 19.633 |
| Yaw (deg) | 12.850 | 10.822 | 38.459 | 22.847 |

## Stage-by-Stage 3-Sigma Error Breakdown

| Stage | Window | 3D Pos RMSE (mm) | 3D Pos 3-Sigma (mm) | Roll 3-Sigma (deg) | Pitch 3-Sigma (deg) | Yaw 3-Sigma (deg) | Cable Avg 3-Sigma (mm) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1: Lift-Off | 0-5 s | 35.037 | 29.415 | 22.734 | 1.833 | 0.785 | 23.242 |
| Stage 2: 6-DOF Spiral | 5-15 s | 70.674 | 33.868 | 23.973 | 28.254 | 40.736 | 83.252 |
| Stage 3: Return Center | 15-20 s | 35.265 | 65.927 | 8.020 | 6.943 | 8.757 | 37.609 |
| Stage 4: 3-Axis Rotation | 20-60 s | 4.777 | 4.924 | 31.951 | 32.532 | 42.063 | 35.376 |

## Generated SVG Figures

- `figures/01_four_stage_3d_trajectory_expected_vs_achieved.svg`
- `figures/02_four_stage_6dof_expected_vs_achieved.svg`
- `figures/03_four_stage_3sigma_error_comparison.svg`
- `figures/04_four_stage_cable_lengths_and_tensions.svg`
