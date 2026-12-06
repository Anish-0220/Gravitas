"""
test_ibvs_docking_integration.py  --  Object-Oriented Verification Suite for
CDPR + IBVS Autonomous Vision Docking with Target Search.

Verifies:
  1. Search Pattern Generator: stationary hold within safe bounds.
  2. State Transitions: SEARCHING -> ACQUIRING -> TRACKING -> DOCKED.
  3. Target lock halt & follow-to-dock behavior.
  4. Closed-loop visual servoing velocity integration & safety clamping.
  5. Bidirectional UDP Telemetry: CDPR pose & cable tensions sent back to Jetson.
  6. Watchdog & link-loss failover.
  7. ControlThread simulation loop sanity check, wrench envelope recovery, petal
     funnel geometry, hard-stop confirmation, and +X horizontal-alignment override.
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "01_CDPR_Core",
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from python_host.config import CDPRConfig, DEFAULT_CONFIG
from python_host.control.actuator_mapping import ActuatorModel
from python_host.control.ibvs_bridge_adapter import DockingState, IBVSBridgeAdapter
from python_host.control.kinematics import CDPRKinematics
from python_host.control.lqr_controller import LQRController
from python_host.control.simulation import CDPRPlantSimulator


class IBVSDockingIntegrationTestSuite:
    """Encapsulated integration verification suite for IBVSBridgeAdapter and CDPR host."""

    def __init__(self, config: CDPRConfig = DEFAULT_CONFIG):
        self.config = config

    def test_1_search_pattern(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST 1: Search Pattern Generator (Target Out of FOV)")
        print("=" * 70)

        cfg = self.config
        adapter = IBVSBridgeAdapter(config=cfg)
        adapter.init_docking(start_pos=np.array([0.0, 0.0, 0.0]), start_ori=np.array([0.0, 0.0, 0.0]), current_time=100.0)
        assert adapter.docking_state == DockingState.SEARCHING, "Must start in SEARCHING"

        T = 1.0 / cfg.search_frequency_hz
        t_samples = np.linspace(100.0, 100.0 + T, 200)

        max_yaw_deg = 0.0
        max_pitch_deg = 0.0
        max_wy_dps = 0.0
        max_wz_dps = 0.0

        for t in t_samples:
            offset, twist = adapter.get_search_pose_offset(t)
            assert np.allclose(offset[:3], 0.0), f"Search offset has non-zero translation: {offset[:3]}"
            assert np.allclose(twist[:3], 0.0), f"Search twist has non-zero translation: {twist[:3]}"

            max_pitch_deg = max(max_pitch_deg, abs(math.degrees(offset[4])))
            max_yaw_deg = max(max_yaw_deg, abs(math.degrees(offset[5])))
            max_wy_dps = max(max_wy_dps, abs(twist[4]))
            max_wz_dps = max(max_wz_dps, abs(twist[5]))

        assert max_yaw_deg <= cfg.search_yaw_amplitude_deg + 1e-4
        assert max_pitch_deg <= cfg.search_pitch_amplitude_deg + 1e-4
        assert max_wy_dps <= cfg.search_angular_speed_degps + 1e-4
        assert max_wz_dps <= cfg.search_angular_speed_degps + 1e-4

        print("  [PASS] Search pattern verified:")
        print(f"         Yaw amplitude:   {max_yaw_deg:.2f} deg (limit: {cfg.search_yaw_amplitude_deg:.1f} deg)")
        print(f"         Pitch amplitude: {max_pitch_deg:.2f} deg (limit: {cfg.search_pitch_amplitude_deg:.1f} deg)")
        print(f"         Max rotation speed: {max(max_wy_dps, max_wz_dps):.2f} deg/s (limit: {cfg.search_angular_speed_degps:.1f} deg/s)")

    def test_2_search_stop_and_track_state_machine(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST 2: Target Detection, Stop Motion & Transition to Tracking")
        print("=" * 70)

        cfg = self.config
        adapter = IBVSBridgeAdapter(config=cfg)
        t0 = 100.0
        adapter.init_docking(start_pos=np.zeros(3), start_ori=np.zeros(3), current_time=t0)

        assert adapter.update_state(t0) == DockingState.SEARCHING

        t1 = 105.0
        with adapter.lock:
            adapter.target_detected = True
            adapter.last_packet_time = t1
            adapter.confidence = 0.95
            adapter.tracking_error_px = 25.0

        assert adapter.update_state(t1) == DockingState.ACQUIRING
        print("  [PASS] Target detected -> transitioned to ACQUIRING")

        eff_twist = adapter.get_effective_twist(t1 + 0.1)
        assert np.allclose(eff_twist, 0.0)
        print("  [PASS] Motion halted during ACQUIRING (rock-solid hold for camera)")

        t2 = t1 + 0.2
        with adapter.lock:
            adapter.last_packet_time = t2
        assert adapter.update_state(t2) == DockingState.ACQUIRING

        t3 = t1 + cfg.ibvs_acquire_stabilize_s + 0.01
        with adapter.lock:
            adapter.last_packet_time = t3
        assert adapter.update_state(t3) == DockingState.TRACKING
        print("  [PASS] Stabilized -> transitioned to TRACKING (IBVS active)")

        t4 = t3 + 1.0
        with adapter.lock:
            adapter.target_detected = False
            adapter.last_packet_time = t4
        # First lost-target tick starts the debounce grace window
        adapter.update_state(t4)
        grace_s = float(getattr(cfg, "ibvs_target_lost_grace_s", 0.35))
        t5 = t4 + grace_s + 0.05
        with adapter.lock:
            adapter.last_packet_time = t5
        assert adapter.update_state(t5) == DockingState.SEARCHING
        print("  [PASS] Target lost (past debounce grace) -> smoothly reverted to SEARCHING")

    def test_3_closed_loop_tracking_and_safety_clamping(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST 3: Closed-Loop IBVS Tracking & Safety Clamping")
        print("=" * 70)

        cfg = self.config
        adapter = IBVSBridgeAdapter(config=cfg)
        t0 = 100.0
        adapter.init_docking(start_pos=np.zeros(3), start_ori=np.zeros(3), current_time=t0)

        adapter.docking_state = DockingState.TRACKING
        adapter.last_packet_time = t0
        with adapter.lock:
            adapter.target_detected = True
            adapter.ibvs_twist = np.array([0.100, 0.050, -0.050, 20.0, 30.0, 10.0])

        twist = adapter.get_effective_twist(t0)
        lin_speed_mmps = np.linalg.norm(twist[:3]) * 1000.0
        ang_speed_dps = np.linalg.norm(twist[3:])

        assert lin_speed_mmps <= cfg.ibvs_max_linear_vel_mps * 1000.0 + 1e-3
        assert ang_speed_dps <= cfg.ibvs_max_angular_vel_degps + 1e-3
        print(f"  [PASS] Safety velocity clamping verified: lin={lin_speed_mmps:.1f} mm/s, ang={ang_speed_dps:.1f} deg/s")

        dt = 0.02
        x_des = np.zeros(12)
        for step in range(500):
            t_curr = t0 + step * dt
            with adapter.lock:
                adapter.last_packet_time = t_curr
                adapter.ibvs_twist = np.array([0.010, 0.0, 0.0, 0.0, 0.0, 5.0])
            x_des, _, _, _ = adapter.compute_docking_step(
                current_pos=np.zeros(3), current_ori=np.zeros(3), dt=dt, current_time=t_curr
            )

        max_yaw_limit = float(getattr(cfg, "max_yaw_deg", 10.0))
        yaw_deg = math.degrees(abs(x_des[5]))
        assert yaw_deg <= max_yaw_limit + 1e-3
        print(f"  [PASS] Yaw strictly clamped within limit: {yaw_deg:.2f} deg <= {max_yaw_limit:.1f} deg")

    def test_4_docking_convergence(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST 4: Docking Convergence & Pose Hold")
        print("=" * 70)

        cfg = self.config
        adapter = IBVSBridgeAdapter(config=cfg)
        t0 = 100.0
        adapter.init_docking(start_pos=np.zeros(3), start_ori=np.zeros(3), current_time=t0)
        adapter.docking_state = DockingState.TRACKING

        with adapter.lock:
            adapter.target_detected = True
            adapter.last_packet_time = t0
            adapter.fcc_mode = "HOLD_POSE"
            adapter.docked_flag = True
            adapter.standoff_z_mm = 72.0
            adapter.standoff_in_tol = True
            adapter.tracking_error_px = 180.0
            adapter.dist_x_mm, adapter.dist_y_mm = 20.0, 0.0
            adapter.lateral_mm = 20.0
            adapter.ibvs_twist = np.zeros(6)

        state = DockingState.TRACKING
        for i in range(20):
            state = adapter.update_state(t0 + i * 0.02)
        assert state == DockingState.TRACKING
        print("  [PASS] 20 mm off-centre at 72 mm depth correctly rejected (no false dock)")

        with adapter.lock:
            adapter.tracking_error_px = 8.0
            adapter.dist_x_mm, adapter.dist_y_mm = 1.5, 0.0
            adapter.lateral_mm = 1.5
            adapter.last_packet_time = t0 + 0.5

        hold_s = float(getattr(cfg, "ibvs_dock_verify_hold_s", 3.5))
        n_steps = int((hold_s + 0.35) / 0.05) + 1
        for i in range(n_steps):
            t_cur = t0 + 0.5 + i * 0.05
            with adapter.lock:
                adapter.last_packet_time = t_cur
            state = adapter.update_state(t_cur)
        assert state == DockingState.DOCKED
        print(f"  [PASS] Docked with centred alignment (1.5 mm lateral, 72 mm depth, {hold_s:.1f}s stationary verify)")

        twist = adapter.get_effective_twist(t0)
        assert np.allclose(twist, 0.0)
        print("  [PASS] Zero velocity held during DOCKED state")

    def test_5_bidirectional_udp_telemetry(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST 5: Bidirectional UDP Telemetry (CDPR -> Jetson HUD)")
        print("=" * 70)

        jetson_rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        jetson_rx_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        jetson_rx_sock.bind(("127.0.0.1", 5006))
        jetson_rx_sock.settimeout(1.0)

        adapter = IBVSBridgeAdapter(config=self.config)
        adapter.last_sender_ip = "127.0.0.1"
        assert adapter.start(), "Failed to start adapter UDP socket"

        try:
            test_pose = np.array([0.015, -0.020, 0.005, 1.2, -2.5, 0.8])
            test_tensions = np.array([12.5, 15.0, 18.2, 9.1, 14.3, 16.7, 11.0, 13.4])
            adapter.send_cdpr_telemetry(
                actual_pose=test_pose,
                cable_tensions_n=test_tensions,
                status="TRACKING",
                mcu_connected=True,
            )

            data, _ = jetson_rx_sock.recvfrom(4096)
            telem = json.loads(data.decode("utf-8"))

            assert telem["source"] == "CDPR_HOST"
            assert telem["status"] == "TRACKING"
            assert telem["mcu_connected"] is True
            assert abs(telem["actual_pose"]["x_m"] - 0.015) < 1e-3
            assert abs(telem["actual_pose"]["pitch_deg"] - (-2.5)) < 1e-1
            assert len(telem["cable_tensions_n"]) == 8
            assert abs(telem["cable_tensions_n"][0] - 12.5) < 1e-1
            print("  [PASS] Valid JSON telemetry received on mock Jetson port 5006")
        finally:
            adapter.stop()
            jetson_rx_sock.close()

    def test_6_watchdog(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST 6: Watchdog Failover on Vision Link Loss")
        print("=" * 70)

        cfg = self.config
        adapter = IBVSBridgeAdapter(config=cfg)
        now = time.time()
        adapter.last_packet_time = now
        assert adapter.is_link_healthy()

        adapter.last_packet_time = now - (cfg.ibvs_watchdog_timeout_s + 0.1)
        assert not adapter.is_link_healthy()
        assert not adapter.is_target_detected()
        print(f"  [PASS] Watchdog correctly flagged link loss after {cfg.ibvs_watchdog_timeout_s}s timeout")

    def test_7_simulation_loop_sanity(self) -> None:
        print("\n" + "=" * 70)
        print("  TEST 7: ControlThread Plant Simulation Sanity Check")
        print("=" * 70)

        cfg = self.config
        kinematics = CDPRKinematics(config=cfg)
        adapter = IBVSBridgeAdapter(config=cfg, kinematics=kinematics)
        adapter.init_docking(start_pos=np.zeros(3), start_ori=np.zeros(3), current_time=0.0)

        actuator = ActuatorModel(config=cfg, kinematics=kinematics)
        controller = LQRController(config=cfg, kinematics=kinematics)
        sim = CDPRPlantSimulator(config=cfg, controller=controller, actuator_model=actuator)

        dt = cfg.control_dt
        tensions = np.zeros(8)
        lens = np.zeros(8)
        for i in range(50):
            t_now = i * dt
            x_des, _, _, _ = adapter.compute_docking_step(
                current_pos=sim.position, current_ori=sim.orientation, dt=dt, current_time=t_now
            )
            tlm = sim.step(x_des, dt=dt)
            tensions = tlm["tensions_n"]
            lens = tlm["cable_lengths_m"]
            assert not np.any(np.isnan(tensions))
            assert not np.any(np.isnan(lens))
            assert not np.any(np.isnan(sim.position))
            assert np.all(tensions >= cfg.tension_min_n - 0.5)
            assert np.all(tensions <= cfg.tension_max_n + 1.0)
            assert np.all(lens >= 0.020)
        print(f"  [PASS] 50-step (1.0s) simulation loop completed cleanly (T in [{np.min(tensions):.1f}, {np.max(tensions):.1f}] N)")

        # Sub-check 1: Out-of-envelope X = -60 mm recovery in 1-DOF
        adapter_rec = IBVSBridgeAdapter(config=cfg, kinematics=kinematics)
        adapter_rec.init_docking(start_pos=np.array([-0.060, 0.0, 0.0]), start_ori=np.zeros(3), current_time=10.0)
        adapter_rec.docking_state = DockingState.TRACKING
        with adapter_rec.lock:
            adapter_rec.target_detected = True
            adapter_rec.last_packet_time = 10.0
            adapter_rec.standoff_z_mm = 163.5
            adapter_rec.dist_x_mm = 18.0
            adapter_rec.dist_y_mm = -6.0
            adapter_rec.lateral_mm = math.hypot(18.0, -6.0)
            adapter_rec.tracking_error_px = 307.5
            adapter_rec.fcc_guidance_phase = "ALIGN_SIDEWAYS"
            adapter_rec.ibvs_twist = np.array([0.0, -0.035, 0.0, 0.0, 0.0, 0.0])

        x_d = np.zeros(12)
        for k in range(120):
            t_k = 10.0 + k * dt
            with adapter_rec.lock:
                adapter_rec.last_packet_time = t_k
            x_d, _, app_tw, _ = adapter_rec.compute_docking_step(
                current_pos=x_d[:3] if k > 0 else np.array([-0.060, 0.0, 0.0]),
                current_ori=np.zeros(3), dt=dt, current_time=t_k,
            )
            assert int(np.count_nonzero(np.abs(app_tw) > 1e-9)) <= 1

        assert x_d[0] > -0.048
        assert x_d[1] < -0.005

        # Sub-check 2: Reject 86.5 mm gap, reject unmated 75.5 mm, confirm mated hard-stop at 75.4 mm
        with adapter_rec.lock:
            adapter_rec.standoff_z_mm = 86.5
            adapter_rec.standoff_in_tol = True
            adapter_rec.docked_flag = True
            adapter_rec.hard_stop = True
            adapter_rec.dist_x_mm, adapter_rec.dist_y_mm = 0.6, -0.2
            adapter_rec.lateral_mm = math.hypot(0.6, -0.2)
            adapter_rec.tracking_error_px = 33.0
        st = DockingState.TRACKING
        for k in range(15):
            t_k = 13.0 + k * dt
            with adapter_rec.lock:
                adapter_rec.last_packet_time = t_k
            st = adapter_rec.update_state(t_k)
        assert st == DockingState.TRACKING

        with adapter_rec.lock:
            adapter_rec.standoff_z_mm = 75.5
            adapter_rec.standoff_in_tol = True
            adapter_rec.docked_flag = False
            adapter_rec.hard_stop = False
        for k in range(15):
            t_k = 13.5 + k * dt
            with adapter_rec.lock:
                adapter_rec.last_packet_time = t_k
            st = adapter_rec.update_state(t_k)
        assert st == DockingState.TRACKING

        docked_step = None
        cur_pos = np.array([0.010, -0.008, 0.005], dtype=np.float64)
        adapter_rec.init_docking(start_pos=cur_pos, start_ori=np.zeros(3), current_time=14.0)
        adapter_rec.docking_state = DockingState.TRACKING
        for k in range(120):
            t_k = 14.0 + k * dt
            yaw_flicker = (25 <= k < 35) or (55 <= k < 65)
            with adapter_rec.lock:
                adapter_rec.target_detected = True
                adapter_rec.last_packet_time = t_k
                adapter_rec.standoff_z_mm = 75.4 + 0.2 * math.sin(0.5 * k)
                adapter_rec.standoff_in_tol = True
                adapter_rec.docked_flag = False
                adapter_rec.hard_stop = False
                adapter_rec.dist_x_mm, adapter_rec.dist_y_mm = -1.2, 0.4
                adapter_rec.lateral_mm = math.hypot(-1.2, 0.4)
                adapter_rec.tracking_error_px = 33.0
                if yaw_flicker:
                    adapter_rec.fcc_guidance_phase = "ALIGN_YAW"
                    adapter_rec.ibvs_twist = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.5])
                else:
                    adapter_rec.fcc_guidance_phase = "FORWARD_DOCK"
                    adapter_rec.ibvs_twist = np.array([0.006, 0.0, 0.0, 0.0, 0.0, 0.0])
            x_m, _, _, st_m = adapter_rec.compute_docking_step(
                current_pos=cur_pos, current_ori=np.zeros(3), dt=dt, current_time=t_k
            )
            cur_pos = x_m[:3].copy()
            if st_m == DockingState.DOCKED:
                docked_step = k
                break
        assert docked_step is not None
        assert cur_pos[0] - 0.010 < 0.008
        print(f"  [PASS] Out-of-envelope recovery & mated hard-stop confirmation (docked in {docked_step * dt:.2f}s)")

        # Sub-check 3: 45-deg petal funnel & saturated-yaw slide-in
        funnel_entry_mm = cfg.petal_funnel_capture_m(0.103) * 1000.0
        funnel_mate_mm = cfg.petal_funnel_capture_m(0.065) * 1000.0
        assert 6.5 <= funnel_entry_mm <= 7.5
        assert abs(funnel_mate_mm - 0.1) < 1e-3

        adapter_slide = IBVSBridgeAdapter(config=cfg, kinematics=kinematics)
        adapter_slide.init_docking(
            start_pos=np.array([0.025, -0.020, 0.010]),
            start_ori=np.array([0.0, 0.0, math.radians(-3.50)]),
            current_time=20.0,
        )
        adapter_slide.docking_state = DockingState.TRACKING
        x_sl = np.zeros(12)
        tw_sl = np.zeros(6)
        for k in range(30):
            t_k = 20.0 + k * dt
            with adapter_slide.lock:
                adapter_slide.target_detected = True
                adapter_slide.last_packet_time = t_k
                adapter_slide.standoff_z_mm = 97.9
                adapter_slide.dist_x_mm, adapter_slide.dist_y_mm = -0.9, 1.4
                adapter_slide.lateral_mm = math.hypot(-0.9, 1.4)
                adapter_slide.tracking_error_px = 28.0
                adapter_slide.fcc_guidance_phase = "ALIGN_YAW"
                adapter_slide.ibvs_twist = np.zeros(6)
            x_sl, _, tw_sl, _ = adapter_slide.compute_docking_step(
                current_pos=x_sl[:3] if k > 0 else np.array([0.025, -0.020, 0.010]),
                current_ori=np.array([0.0, 0.0, math.radians(-3.50)]),
                dt=dt, current_time=t_k,
            )
            assert int(np.count_nonzero(np.abs(tw_sl) > 1e-9)) <= 1
        assert tw_sl[0] > 0.005

        # Sub-check 4: Open-loop ref_pos drift & +X override
        adapter_jog = IBVSBridgeAdapter(config=cfg, kinematics=kinematics)
        adapter_jog.init_docking(start_pos=np.array([-0.100, 0.0, 0.0]), start_ori=np.zeros(3), current_time=30.0)
        assert not adapter_jog.workspace_limited
        adapter_jog.docking_state = DockingState.TRACKING
        x_jg = np.zeros(12)
        for k in range(40):
            t_k = 30.0 + k * dt
            with adapter_jog.lock:
                adapter_jog.target_detected = True
                adapter_jog.last_packet_time = t_k
                adapter_jog.standoff_z_mm = 126.5
                adapter_jog.dist_x_mm, adapter_jog.dist_y_mm = -0.6, -21.1 + 0.4 * k
                adapter_jog.lateral_mm = math.hypot(adapter_jog.dist_x_mm, adapter_jog.dist_y_mm)
                adapter_jog.tracking_error_px = 180.0
                adapter_jog.fcc_guidance_phase = "ALIGN_VERTICAL"
                adapter_jog.ibvs_twist = np.array([0.0, 0.0, 0.025, 0.0, 0.0, 0.0])
            x_jg, _, _, _ = adapter_jog.compute_docking_step(
                current_pos=x_jg[:3] if k > 0 else np.array([-0.100, 0.0, 0.0]),
                current_ori=np.zeros(3), dt=dt, current_time=t_k,
            )
            assert not adapter_jog.workspace_limited
        assert x_jg[2] > 0.015

        adapter_seat = IBVSBridgeAdapter(config=cfg, kinematics=kinematics)
        seat_pos = np.array([0.0557, 0.0, -0.0297], dtype=np.float64)
        adapter_seat.init_docking(start_pos=seat_pos, start_ori=np.zeros(3), current_time=40.0)
        adapter_seat.docking_state = DockingState.TRACKING
        docked_222209 = None
        for k in range(90):
            t_k = 40.0 + k * dt
            with adapter_seat.lock:
                adapter_seat.target_detected = True
                adapter_seat.last_packet_time = t_k
                adapter_seat.standoff_z_mm = 75.8 + 0.15 * math.sin(0.4 * k)
                adapter_seat.standoff_in_tol = True
                adapter_seat.docked_flag = False
                adapter_seat.hard_stop = False
                adapter_seat.dist_x_mm, adapter_seat.dist_y_mm = -1.5, 1.4
                adapter_seat.lateral_mm = math.hypot(-1.5, 1.4)
                adapter_seat.tracking_error_px = 32.0
                adapter_seat.fcc_guidance_phase = "FORWARD_DOCK"
                adapter_seat.ibvs_twist = np.array([0.0084, 0.0, 0.0, 0.0, 0.0, 0.0])
            x_st, _, _, st_222209 = adapter_seat.compute_docking_step(
                current_pos=seat_pos, current_ori=np.zeros(3), dt=dt, current_time=t_k
            )
            seat_pos = x_st[:3].copy()
            assert not adapter_seat.workspace_limited
            if st_222209 == DockingState.DOCKED:
                docked_222209 = k
                break
        assert docked_222209 is not None

        adapter_xov = IBVSBridgeAdapter(config=cfg, kinematics=kinematics)
        xov_pos = np.array([0.035, -0.075, -0.045], dtype=np.float64)
        xov_ori = np.array([0.0, math.radians(-5.5), math.radians(-6.5)], dtype=np.float64)
        adapter_xov.init_docking(start_pos=xov_pos, start_ori=xov_ori, current_time=50.0)
        adapter_xov.docking_state = DockingState.TRACKING
        for k in range(100):
            t_k = 50.0 + k * dt
            with adapter_xov.lock:
                adapter_xov.target_detected = True
                adapter_xov.last_packet_time = t_k
                adapter_xov.standoff_z_mm = max(72.0, 86.0 - 0.15 * k)
                adapter_xov.dist_x_mm, adapter_xov.dist_y_mm = -0.6, 0.5
                adapter_xov.lateral_mm = math.hypot(-0.6, 0.5)
                adapter_xov.tracking_error_px = 34.0
                adapter_xov.fcc_guidance_phase = "COUPLED_6DOF"
                adapter_xov.ibvs_twist = np.array([0.010, -0.008, -0.005, 0.0, -1.0, -1.0])
            x_xo, _, tw_xo, _ = adapter_xov.compute_docking_step(
                current_pos=xov_pos, current_ori=xov_ori, dt=dt, current_time=t_k
            )
            xov_pos = x_xo[:3].copy()
            assert not adapter_xov.workspace_limited
            assert tw_xo[0] > 0.0 and np.allclose(tw_xo[1:], 0.0)
        assert xov_pos[0] >= 0.050
        print(f"  [PASS] ArUco-depth-anchored workspace & +X override verified (X={xov_pos[0]*1000:+.1f} mm)")

    def run_all(self, include_udp: bool = True) -> None:
        print("=" * 70)
        print("  CDPR + IBVS VISION DOCKING INTEGRATION TEST SUITE")
        print("=" * 70)
        self.test_1_search_pattern()
        self.test_2_search_stop_and_track_state_machine()
        self.test_3_closed_loop_tracking_and_safety_clamping()
        self.test_4_docking_convergence()
        if include_udp:
            self.test_5_bidirectional_udp_telemetry()
        self.test_6_watchdog()
        self.test_7_simulation_loop_sanity()
        print("\n" + "=" * 70)
        print("  >>> ALL CDPR + IBVS INTEGRATION TESTS PASSED SUCCESSFULLY! <<<")
        print("=" * 70 + "\n")


# Backward-compatible module-level test wrappers
def test_1_search_pattern():
    IBVSDockingIntegrationTestSuite().test_1_search_pattern()


def test_2_search_stop_and_track_state_machine():
    IBVSDockingIntegrationTestSuite().test_2_search_stop_and_track_state_machine()


def test_3_closed_loop_tracking_and_safety_clamping():
    IBVSDockingIntegrationTestSuite().test_3_closed_loop_tracking_and_safety_clamping()


def test_4_docking_convergence():
    IBVSDockingIntegrationTestSuite().test_4_docking_convergence()


def test_5_bidirectional_udp_telemetry():
    IBVSDockingIntegrationTestSuite().test_5_bidirectional_udp_telemetry()


def test_6_watchdog():
    IBVSDockingIntegrationTestSuite().test_6_watchdog()


def test_7_simulation_loop_sanity():
    IBVSDockingIntegrationTestSuite().test_7_simulation_loop_sanity()


def run_all_tests():
    IBVSDockingIntegrationTestSuite().run_all(include_udp=True)


if __name__ == "__main__":
    run_all_tests()
