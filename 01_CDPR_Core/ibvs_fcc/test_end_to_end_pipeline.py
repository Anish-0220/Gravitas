"""
End-to-End Automated Test Suite for GRAVITAS FCC Hierarchical IBVS Pipeline.

Object-oriented verification suite covering all 7 domains:
1. Nested hierarchical target generation & dual optical feature detection.
2. Analytical FOV margin Phi(Z) metric and close-range truncation detection.
3. Continuous sigmoidal blending w(Z) across transition band [200 mm, 300 mm].
4. Normalized feature coordinates and exact analytical interaction matrix L_s.
5. Hill-Clohessy-Wiltshire (HCW) orbital feedforward W, LQG/LQR wrench F_u, and standoff bands.
6. 50 Hz binary serialized UART DMA telemetry (0xAA55, 6x float32, float32, uint8, CRC16).
7. UDP Telemetry loopback with MockGravitasServer (cleanly torn down).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from typing import Tuple

import cv2
import numpy as np

base_dir = os.path.dirname(os.path.abspath(__file__))
fcc_dir = os.path.join(base_dir, "fcc_jetson") if os.path.exists(os.path.join(base_dir, "fcc_jetson")) else base_dir
sim_dir = os.path.join(base_dir, "sim_bridge") if os.path.exists(os.path.join(base_dir, "sim_bridge")) else base_dir

if fcc_dir not in sys.path:
    sys.path.insert(0, fcc_dir)
if sim_dir not in sys.path:
    sys.path.insert(0, sim_dir)

from generate_docking_target import generate_a4_docking_sheet
from feature_detector import DockingTargetDetector
from ibvs_controller_node import IBVSControllerNode
from fcc_comms import BinaryTelemetryCodec, FCCCommsClient, parse_binary_packet, serialize_binary_packet
from mock_gravitas_server import MockGravitasServer


class EndToEndPipelineTestSuite:
    """Encapsulated end-to-end verification suite for the Jetson FCC IBVS pipeline."""

    def __init__(self, width: int = 1280, height: int = 720, hfov_deg: float = 60.0):
        self.width = int(width)
        self.height = int(height)
        self.hfov_deg = float(hfov_deg)
        self.camera_matrix, self.dist_coeffs = self._build_synthetic_intrinsics()

    def _build_synthetic_intrinsics(self) -> Tuple[np.ndarray, np.ndarray]:
        focal = (self.width / 2.0) / np.tan(np.radians(self.hfov_deg / 2.0))
        cam_mat = np.array([
            [focal, 0.0, self.width / 2.0],
            [0.0, focal, self.height / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist = np.zeros((5, 1), dtype=np.float64)
        return cam_mat, dist

    def test_hierarchical_target_generation_and_detection(self) -> None:
        print("\n--- TEST 1: Hierarchical Target Generation & Dual Optical Detection ---")
        with tempfile.TemporaryDirectory(prefix="gravitas_target_test_") as tmp_dir:
            test_img_path = os.path.join(tmp_dir, "test_target.png")
            test_pdf_path = os.path.join(tmp_dir, "test_target.pdf")

            # Generate as-built 100mm outer collar + 20mm inner ArUco micro-target
            generate_a4_docking_sheet(
                output_pdf=test_pdf_path,
                output_png=test_img_path,
                target_type="circular",
                outer_size_mm=100.0,
                inner_size_mm=20.0,
                collar_width_mm=12.0,
                inner_marker_id=1,
                dpi=300,
            )
            assert os.path.exists(test_img_path), "Target PNG generation failed"
            assert os.path.exists(test_pdf_path), "Target PDF generation failed"

            detector = DockingTargetDetector(
                camera_matrix=self.camera_matrix,
                dist_coeffs=self.dist_coeffs,
                target_type="hierarchical",
                outer_size_m=0.100,
                inner_size_m=0.020,
                target_id=1,
            )

            # Crop 160x160 mm region around target center (c_x = 105 mm, c_y = 98 mm at 300 DPI)
            # and render onto 1280x720 canvas -> simulated standoff Z ~ 0.277 m (dual-scale valid)
            img = cv2.imread(test_img_path)
            assert img is not None, "Failed to read generated target PNG"
            px_per_mm = 300.0 / 25.4
            cx_px = img.shape[1] // 2
            cy_px = int(round(98.0 * px_per_mm))
            half_crop = int(round(80.0 * px_per_mm))
            crop = img[
                max(0, cy_px - half_crop):min(img.shape[0], cy_px + half_crop),
                max(0, cx_px - half_crop):min(img.shape[1], cx_px + half_crop),
            ]
            sim_size = 640
            sim_view = cv2.resize(crop, (sim_size, sim_size), interpolation=cv2.INTER_AREA)

            frame = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255
            y_off, x_off = (self.height - sim_size) // 2, (self.width - sim_size) // 2
            frame[y_off:y_off + sim_size, x_off:x_off + sim_size] = sim_view

            res = detector.detect(frame)

        assert res["detected"], "Hierarchical detection failed"
        assert res["inner_detected"], "Inner ArUco micro-target not detected"
        assert res["features_2d_in"] is not None and res["features_2d_in"].shape == (4, 2), "Inner feature shape mismatch"
        assert res["features_norm_in"] is not None and res["features_norm_in"].shape == (4, 2), "Normalized inner features mismatch"
        assert res["reprojection_error"] < 1.5, f"Reprojection error too high: {res['reprojection_error']}"

        print(f"  [PASS] Hierarchical target detected (Outer: {res['outer_detected']}, Inner: {res['inner_detected']})")
        print(f"  [PASS] Estimated Standoff Z: {res['standoff_z'] * 1000:.1f} mm, Reproj Error: {res['reprojection_error']:.3f} px")

    def test_analytical_fov_margin_and_truncation(self) -> None:
        print("\n--- TEST 2: Analytical FOV Margin Metric & Truncation Threshold ---")
        detector = DockingTargetDetector(
            camera_matrix=self.camera_matrix,
            dist_coeffs=self.dist_coeffs,
            outer_size_m=0.100,
            inner_size_m=0.020,
        )

        phi_far, _, _ = detector.compute_fov_margin(
            z=0.50, delta_x=0.0, delta_y=0.0, img_width=self.width, img_height=self.height
        )
        assert phi_far > 0.3, f"Expected comfortable FOV margin > 0.3 at 0.5m, got {phi_far}"
        print(f"  [PASS] Standoff Z=0.50m (Centered): FOV Margin Phi = {phi_far:+.3f} > 0")

        phi_close, _, _ = detector.compute_fov_margin(
            z=0.08, delta_x=0.0, delta_y=0.0, img_width=self.width, img_height=self.height
        )
        assert phi_close <= 0.0, f"Expected FOV truncation (Phi <= 0) at 0.08m, got {phi_close}"
        print(f"  [PASS] Standoff Z=0.08m (Close Proximity): FOV Margin Phi = {phi_close:+.3f} <= 0")

        phi_offset, phi_x_off, _ = detector.compute_fov_margin(
            z=0.25, delta_x=0.18, delta_y=0.0, img_width=self.width, img_height=self.height
        )
        assert phi_x_off < phi_far, "Lateral offset must reduce FOV margin"
        print(f"  [PASS] Lateral Offset Delta_X=180mm: FOV Margin Phi = {phi_offset:+.3f}")

    def test_sigmoidal_scale_blending_weights(self) -> None:
        print("\n--- TEST 3: Continuous Sigmoidal Scale Blending across [200 mm, 300 mm] ---")
        controller = IBVSControllerNode(
            camera_matrix=self.camera_matrix,
            outer_size_m=0.100,
            inner_size_m=0.020,
            standoff_depth_m=0.073,
            z_min_m=0.200,
            z_max_m=0.300,
            beta_steepness=80.0,
        )

        w_mid = controller.compute_blending_weight(0.250)
        assert abs(w_mid - 0.50) < 0.001, f"Expected w(0.250) = 0.50, got {w_mid}"

        w_far = controller.compute_blending_weight(0.380)
        assert w_far > 0.98, f"Expected w(0.380) > 0.98, got {w_far}"

        w_near = controller.compute_blending_weight(0.140)
        assert w_near < 0.02, f"Expected w(0.140) < 0.02, got {w_near}"

        z_samples = np.linspace(0.15, 0.45, 30)
        weights = [controller.compute_blending_weight(z) for z in z_samples]
        assert np.all(np.diff(weights) >= 0.0), "Blending weight must be monotonically non-decreasing with Z"
        print(f"  [PASS] Evaluated Sigmoid Blending: w(0.14m)={w_near:.4f}, w(0.25m)={w_mid:.4f}, w(0.38m)={w_far:.4f}")

    def test_interaction_matrix_and_normalized_coordinates(self) -> None:
        print("\n--- TEST 4: Normalized Image Coordinates & Analytical Interaction Matrix L_s ---")
        controller = IBVSControllerNode(
            camera_matrix=self.camera_matrix, outer_size_m=0.100, inner_size_m=0.020
        )

        norm_pts_out = controller.desired_features_norm_out
        depths = np.array([0.35, 0.35, 0.35, 0.35])
        L_s_out = controller.compute_interaction_matrix(norm_pts_out, depths)
        assert L_s_out.shape == (8, 6), f"Expected shape (8, 6), got {L_s_out.shape}"
        rank_out = np.linalg.matrix_rank(L_s_out)
        assert rank_out == 6, f"Expected full column rank 6, got {rank_out}"
        print(f"  [PASS] Single-Scale Interaction Matrix L_s: Shape = {L_s_out.shape}, Rank = {rank_out}")

        norm_pts_in = controller.desired_features_norm_in
        L_s_in = controller.compute_interaction_matrix(norm_pts_in, depths)
        L_s_composite = np.vstack([0.50 * L_s_out, 0.50 * L_s_in])
        assert L_s_composite.shape == (16, 6), f"Expected composite shape (16, 6), got {L_s_composite.shape}"
        rank_comp = np.linalg.matrix_rank(L_s_composite)
        assert rank_comp == 6, f"Expected composite full column rank 6, got {rank_comp}"
        print(f"  [PASS] Composite Blended Interaction Matrix L_s: Shape = {L_s_composite.shape}, Rank = {rank_comp}")

    def test_hcw_orbital_dynamics_and_commanded_wrench(self) -> None:
        print("\n--- TEST 5: Hill-Clohessy-Wiltshire (HCW) Feedforward & Control Wrench F_u ---")
        controller = IBVSControllerNode(
            camera_matrix=self.camera_matrix,
            outer_size_m=0.100,
            inner_size_m=0.020,
            standoff_depth_m=0.073,
            k_r=8.0,
            l_d=15.0,
            eta=0.05,
            k_epsilon=0.5,
            epsilon=0.01,
        )
        controller.set_mode("IBVS_ACTIVE")

        # 1. Verify HCW relative dynamics feedforward
        c_rho = np.array([0.02, -0.01, 0.30])
        C_Lc = np.eye(3)
        W_hcw = controller.compute_hcw_feedforward(c_rho, C_Lc)
        assert W_hcw.shape == (6,), f"Expected W shape (6,), got {W_hcw.shape}"
        assert abs(W_hcw[0]) > 0 or abs(W_hcw[2]) > 0, "HCW gravitational gradient must be non-zero"
        print(f"  [PASS] HCW Drift Vector W: W_trans = {W_hcw[:3]}, W_rot = {W_hcw[3:]}")

        # 2. Synthetic displaced detection (also verify None tvec / C_Lc safety)
        displaced_norm = controller.desired_features_norm_out + np.array([0.05, -0.03])
        mock_detection = {
            "detected": True,
            "outer_detected": True,
            "inner_detected": True,
            "features_norm_out": displaced_norm,
            "features_norm_in": controller.desired_features_norm_in + np.array([0.05, -0.03]),
            "features_depth_out": np.array([0.28, 0.28, 0.28, 0.28]),
            "features_depth_in": np.array([0.28, 0.28, 0.28, 0.28]),
            "standoff_z": 0.280,
            "phi_fov": 0.35,
            "tvec": c_rho.reshape(3, 1),
            "C_Lc": C_Lc,
            "confidence": 0.98,
        }
        t0 = time.time()
        twist, debug = controller.compute_control_step(mock_detection, current_time=t0)

        assert "wrench_Fu" in debug and len(debug["wrench_Fu"]) == 6, "Wrench F_u must have 6 DOFs"
        v_lin = np.linalg.norm(twist[:3])
        w_ang = np.linalg.norm(twist[3:])
        assert v_lin <= 0.035001, f"Linear velocity {v_lin * 1000} mm/s exceeded 35 mm/s limit"
        assert w_ang <= 15.0001, f"Angular velocity {w_ang} deg/s exceeded 15 deg/s limit"

        # Verify None tvec/C_Lc does not crash compute_control_step
        mock_none_tvec = dict(mock_detection, tvec=None, C_Lc=None)
        twist_none, _ = controller.compute_control_step(mock_none_tvec, current_time=t0 + 0.01)
        assert twist_none.shape == (6,)

        # 3. Verify Standoff Tolerance (calibrated 73.0 +/- 5.0 mm = 68.0..78.0 mm)
        assert abs(controller.standoff_tolerance_m - 0.005) < 1e-9, (
            f"Expected 0.005 m tolerance, got {controller.standoff_tolerance_m}"
        )
        assert abs(debug["standoff_tolerance_mm"] - 5.0) < 1e-6

        mock_in_tol = {
            "detected": True,
            "outer_detected": True,
            "inner_detected": True,
            "features_norm_out": controller.desired_features_norm_out,
            "features_norm_in": controller.desired_features_norm_in,
            "standoff_z": 0.075,
            "tvec": np.array([[0.0], [0.0], [0.075]]),
            "C_Lc": np.eye(3),
            "phi_fov": 1.0,
            "confidence": 1.0,
        }
        _, debug_tol = controller.compute_control_step(mock_in_tol, current_time=t0 + 0.03)
        assert debug_tol["standoff_in_tolerance"] is True, "Expected in-tolerance for Z=75mm with 73+-5mm"
        assert abs(debug_tol["standoff_delta_mm"] - 2.0) < 0.1

        mock_out_tol = dict(mock_in_tol, standoff_z=0.100, tvec=np.array([[0.0], [0.0], [0.100]]))
        _, debug_out_tol = controller.compute_control_step(mock_out_tol, current_time=t0 + 0.06)
        assert debug_out_tol["standoff_in_tolerance"] is False, "Expected out-of-tolerance for Z=100mm"
        print(
            f"  [PASS] Standoff Tolerance (73.0 +/- 5.0 mm) verified: "
            f"Z=75mm -> {debug_tol['standoff_in_tolerance']}, Z=100mm -> {debug_out_tol['standoff_in_tolerance']}"
        )

    def test_binary_dma_telemetry_serialization_and_crc(self) -> None:
        print("\n--- TEST 6: Binary DMA Telemetry Serialization (33-byte Packet) & CRC16 ---")
        wrench = [0.015, -0.008, 0.022, 0.12, -0.05, 0.03]
        standoff_z = 0.245
        status_flag = 0x1F

        packet = BinaryTelemetryCodec.serialize_binary_packet(wrench, standoff_z, status_flag)
        assert packet == serialize_binary_packet(wrench, standoff_z, status_flag)
        assert len(packet) == 33, f"Expected 33 bytes, got {len(packet)}"
        assert packet[0] == 0xAA and packet[1] == 0x55

        parsed = parse_binary_packet(packet)
        assert parsed is not None and parsed["valid"] is True
        assert abs(parsed["standoff_z_m"] - standoff_z) < 1e-4
        assert parsed["status_flag"] == status_flag

        corrupted = bytearray(packet)
        corrupted[10] ^= 0xFF
        assert parse_binary_packet(bytes(corrupted)) is None
        print(f"  [PASS] Binary UART DMA Packet: 33 Bytes OK (Header: 0xAA55, CRC16: 0x{parsed['crc16']:04X})")

    def test_udp_hil_loopback(self) -> None:
        print("\n--- TEST 7: UDP Telemetry & HIL Server Bridge ---")
        server = MockGravitasServer(listen_port=15005, client_ip="127.0.0.1", client_port=15006, rate_hz=50.0)
        comms = FCCCommsClient(host_ip="127.0.0.1", host_port=15005, bind_port=15006)
        try:
            server.start_background()
            time.sleep(0.08)
            assert comms.start(), "Failed to bind FCC client socket"

            comms.send_command(
                mode="IBVS_ACTIVE",
                control_type="TWIST",
                twist=[0.015, -0.005, 0.010, 0.5, -0.2, 0.1],
                vision_status={"target_detected": True, "confidence": 0.98, "tracking_error_px": 1.8},
            )
            time.sleep(0.12)

            healthy, telem, rtt = comms.get_telemetry()
            assert healthy, "Watchdog should be healthy after server responses"
            assert telem.get("mcu_connected", False), "MCU connected flag missing"
            assert len(telem.get("cable_tensions_n", [])) == 8, "8-cable tensions missing"
            assert abs(telem.get("actual_twist", {}).get("vx_mps", 0.0) - 0.015) < 1e-4, "Mock server failed to echo actual twist"
            print(f"  [PASS] UDP Bi-directional link established. RTT: {rtt:.2f} ms")
        finally:
            comms.stop()
            server.stop()
        print("  [PASS] UDP Comms test cleanly completed.")

    def run_all(self) -> None:
        print("=" * 70)
        print("RUNNING GRAVITAS HIERARCHICAL IBVS HARDWARE TESTBED VERIFICATION SUITE")
        print("=" * 70)
        self.test_hierarchical_target_generation_and_detection()
        self.test_analytical_fov_margin_and_truncation()
        self.test_sigmoidal_scale_blending_weights()
        self.test_interaction_matrix_and_normalized_coordinates()
        self.test_hcw_orbital_dynamics_and_commanded_wrench()
        self.test_binary_dma_telemetry_serialization_and_crc()
        self.test_udp_hil_loopback()
        print("\n" + "=" * 70)
        print("ALL 7 VERIFICATION SUITE TESTS PASSED SUCCESSFULLY!")
        print("=" * 70)


# Backward-compatible module-level test function wrappers
def test_hierarchical_target_generation_and_detection():
    EndToEndPipelineTestSuite().test_hierarchical_target_generation_and_detection()


def test_analytical_fov_margin_and_truncation():
    EndToEndPipelineTestSuite().test_analytical_fov_margin_and_truncation()


def test_sigmoidal_scale_blending_weights():
    EndToEndPipelineTestSuite().test_sigmoidal_scale_blending_weights()


def test_interaction_matrix_and_normalized_coordinates():
    EndToEndPipelineTestSuite().test_interaction_matrix_and_normalized_coordinates()


def test_hcw_orbital_dynamics_and_commanded_wrench():
    EndToEndPipelineTestSuite().test_hcw_orbital_dynamics_and_commanded_wrench()


def test_binary_dma_telemetry_serialization_and_crc():
    EndToEndPipelineTestSuite().test_binary_dma_telemetry_serialization_and_crc()


def test_udp_hil_loopback():
    EndToEndPipelineTestSuite().test_udp_hil_loopback()


if __name__ == "__main__":
    EndToEndPipelineTestSuite().run_all()
