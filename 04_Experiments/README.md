# 04_Experiments — Hardware-in-the-Loop Validation Campaigns

This box contains the physical testbed experimental datasets, vector figures, synchronized stitched videos, and analysis scripts:

- **`four_stage_mission_test/`** — Open-vision 4-stage 6-DOF trajectory tracking validation:
  - `four_stage_mission_test.mp4` — Synchronized SDR H.264 validation video with live 6-DOF telemetry banner.
  - `logs/flight_20261129_045645.csv`, `report.md`, and 4 vector `.svg` figures.
- **`ibvs_21_runs/`** — 21-run physical HIL autonomous docking campaign:
  - `ibvs_all_21_runs_end_to_end.mp4` — Complete end-to-end 21-run compilation with chapter title cards.
  - `runs/run_01/` – `runs/run_21/` — Self-contained run folders, each containing `run_XX_stitched.mp4` (synchronized dual-view POV + External video with live telemetry), `flight_log.csv`, `metadata.json`, and per-run `.svg` plots.
  - `summary_metrics.csv`, `report.md`, and campaign summary `.svg` figures.
- **`analysis_scripts/`** — Vector plot generator (`run_experiment_analysis.py`), dual-view video synchronizer & stitcher (`stitch_videos.py`), and stratified test-matrix derivation documents.
