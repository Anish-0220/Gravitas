"""
Hierarchical Target Feature Detector Module for Autonomous Spacecraft IBVS.

Detects nested hierarchical docking constellations (outer collar + inner micro-target)
with subpixel precision, computes normalized image plane coordinates, evaluates
analytical FOV margins, and performs metric PnP depth recovery to supply accurate
depths and pose transforms to the IBVS guidance controller.
"""

import cv2
import numpy as np
import time
from typing import List, Optional, Tuple, Dict, Any


class DockingTargetDetector:
    """
    Detects nested hierarchical docking target features:
    - Outer Target (s_out): 180 x 180 mm bounding fiducial collar
    - Inner Micro-Target (s_in): 30 x 30 mm co-axial micro-fiducial (ArUco ID 1)

    Computes normalized coordinates (x_i, y_i), analytical FOV margins Phi(Z),
    and metric PnP poses for both scales.
    """
    def __init__(self,
                 camera_matrix: np.ndarray,
                 dist_coeffs: np.ndarray,
                 target_type: str = "hierarchical",
                 outer_size_m: float = 0.100,  # 100 mm outer collar
                 inner_size_m: float = 0.020,  # 20 mm inner micro-target
                 marker_size_m: Optional[float] = None,  # Legacy alias
                 target_id: int = 1,
                 aruco_dict_id: int = 0):       # 0 = DICT_4X4_50
        """
        Initialize the hierarchical docking target detector.

        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            dist_coeffs: Camera distortion coefficients
            target_type: 'hierarchical', 'aruco', or 'optical_dots'
            outer_size_m: Physical width/height of outer collar in meters (default: 0.100 m)
            inner_size_m: Physical width/height of inner micro-target in meters (default: 0.020 m)
            marker_size_m: Compatibility alias (if set and outer_size_m not overridden)
            target_id: ArUco marker ID for inner micro-target (default: 1)
            aruco_dict_id: OpenCV ArUco dictionary ID (default: 0 for DICT_4X4_50)
        """
        self.camera_matrix = np.ascontiguousarray(camera_matrix, dtype=np.float64)
        self.dist_coeffs = np.ascontiguousarray(dist_coeffs, dtype=np.float64)
        self.target_type = target_type

        # Intrinsic parameters
        self.fx = float(self.camera_matrix[0, 0])
        self.fy = float(self.camera_matrix[1, 1])
        self.cx = float(self.camera_matrix[0, 2])
        self.cy = float(self.camera_matrix[1, 2])

        # Target physical sizing
        if marker_size_m is not None and marker_size_m > 0.05:
            self.outer_size_m = marker_size_m
        else:
            self.outer_size_m = outer_size_m
        self.inner_size_m = inner_size_m
        self.target_id = target_id
        self.target_type = str(target_type).lower()

        # 3D object points in target frame (centered at origin, coplanar Z=0)
        half_out = self.outer_size_m / 2.0
        # Circular ISS Target: Zenith [0, -R], Starboard [R, 0], Nadir [0, R], Port [-R, 0]
        self.obj_points_out_circ = np.ascontiguousarray(np.array([
            [0.0, -half_out, 0.0],
            [half_out, 0.0, 0.0],
            [0.0, half_out, 0.0],
            [-half_out, 0.0, 0.0]
        ], dtype=np.float32))

        # Square Collar Target: Top-Left, Top-Right, Bottom-Right, Bottom-Left
        self.obj_points_out_sq = np.ascontiguousarray(np.array([
            [-half_out, -half_out, 0.0],
            [ half_out, -half_out, 0.0],
            [ half_out,  half_out, 0.0],
            [-half_out,  half_out, 0.0]
        ], dtype=np.float32))

        if self.target_type in ["circular", "iss", "idss"]:
            self.obj_points_out = self.obj_points_out_circ
        else:
            self.obj_points_out = self.obj_points_out_sq

        half_in = self.inner_size_m / 2.0
        self.obj_points_in = np.ascontiguousarray(np.array([
            [-half_in, -half_in, 0.0],
            [ half_in, -half_in, 0.0],
            [ half_in,  half_in, 0.0],
            [-half_in,  half_in, 0.0]
        ], dtype=np.float32))

        # Legacy compatibility alias
        self.obj_points = self.obj_points_out
        # Attitude board: 8 mm markers (IDs 10-13) configured to clear the 3 45-deg guiding petals.
        # Petal tips intrude radially to R_tip = 25.86 mm (80 mm ID - 20 mm * sin(45 deg)).
        # Cardinal layout (default): tags at (0, -16), (16, 0), (0, 16), (-16, 0) mm.
        # Max corner radius = 20.39 mm (clearance to petal tips = 5.47 mm).
        # Diagonal layout: tags at (+/-12, +/-12) mm.
        # Max corner radius = 22.63 mm (clearance to petal tips = 3.23 mm).
        self.board_marker_m = 0.008
        self.board_ids_cardinal = {
            10: ( 0.000, -0.016),  # Zenith [-Z]
            11: ( 0.016,  0.000),  # Starboard [+Y]
            12: ( 0.000,  0.016),  # Nadir [+Z]
            13: (-0.016,  0.000)   # Port [-Y]
        }
        self.board_ids_diagonal = {
            10: (-0.012, -0.012),  # Zenith-Port
            11: ( 0.012, -0.012),  # Zenith-Starboard
            12: ( 0.012,  0.012),  # Nadir-Starboard
            13: (-0.012,  0.012)   # Nadir-Port
        }
        self.board_ids_legacy = {
            10: (-0.020, -0.020), 11: (0.020, -0.020),
            12: (0.020, 0.020), 13: (-0.020, 0.020)
        }
        self.board_ids = self.board_ids_cardinal

        # Setup ArUco Detector safely across OpenCV versions
        self.aruco_dict = None
        self.aruco_params = None
        self.detector = None

        try:
            if hasattr(cv2, 'aruco'):
                dict_id = int(aruco_dict_id) if isinstance(aruco_dict_id, (int, np.integer)) else 0
                if hasattr(cv2.aruco, "getPredefinedDictionary"):
                    try:
                        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
                    except Exception:
                        pass
                if self.aruco_dict is None and hasattr(cv2.aruco, "Dictionary_get"):
                    try:
                        self.aruco_dict = cv2.aruco.Dictionary_get(dict_id)
                    except Exception:
                        pass

                if hasattr(cv2.aruco, "DetectorParameters_create"):
                    self.aruco_params = cv2.aruco.DetectorParameters_create()
                elif hasattr(cv2.aruco, "DetectorParameters"):
                    try:
                        self.aruco_params = cv2.aruco.DetectorParameters()
                    except Exception:
                        self.aruco_params = None

                if self.aruco_params is not None:
                    try:
                        if hasattr(cv2.aruco, "CORNER_REFINE_CONTOUR"):
                            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
                        elif hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
                            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                        self.aruco_params.cornerRefinementWinSize = 3
                        self.aruco_params.cornerRefinementMaxIterations = 30
                        self.aruco_params.cornerRefinementMinAccuracy = 0.01
                        # Enhance detection range: support large marker footprint and indoor contrast at close proximity
                        if hasattr(self.aruco_params, "adaptiveThreshWinSizeMin"):
                            self.aruco_params.adaptiveThreshWinSizeMin = 3
                        if hasattr(self.aruco_params, "adaptiveThreshWinSizeMax"):
                            self.aruco_params.adaptiveThreshWinSizeMax = 53
                        if hasattr(self.aruco_params, "adaptiveThreshWinSizeStep"):
                            self.aruco_params.adaptiveThreshWinSizeStep = 10
                        if hasattr(self.aruco_params, "minMarkerPerimeterRate"):
                            self.aruco_params.minMarkerPerimeterRate = 0.01
                        if hasattr(self.aruco_params, "maxMarkerPerimeterRate"):
                            self.aruco_params.maxMarkerPerimeterRate = 4.0
                        if hasattr(self.aruco_params, "errorCorrectionRate"):
                            self.aruco_params.errorCorrectionRate = 1.0
                        if hasattr(self.aruco_params, "perspectiveRemovePixelPerCell"):
                            self.aruco_params.perspectiveRemovePixelPerCell = 8
                        if hasattr(self.aruco_params, "minMarkerDistanceRate"):
                            self.aruco_params.minMarkerDistanceRate = 0.08
                    except Exception:
                        pass

                if hasattr(cv2.aruco, "ArucoDetector") and self.aruco_dict is not None and self.aruco_params is not None:
                    try:
                        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
                    except Exception:
                        self.detector = None
        except Exception as e:
            print(f"[Detector] ArUco initialization notice: {e}")

        # Tracking and depth smoothing state
        self.last_rvec: Optional[np.ndarray] = None
        self.last_tvec: Optional[np.ndarray] = None
        self.last_inner_tvec: Optional[np.ndarray] = None
        self.last_inner_rvec: Optional[np.ndarray] = None
        self.last_inner_features_2d: Optional[np.ndarray] = None
        self.last_inner_features_norm: Optional[np.ndarray] = None
        self.last_inner_features_depth: Optional[np.ndarray] = None
        self.last_inner_time: float = 0.0
        self._z_spike_count: int = 0
        self.filtered_tvec: Optional[np.ndarray] = None
        self.tracking_confidence: float = 0.0
        try:
            self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        except Exception:
            self._clahe = None

    def compute_normalized_features(self, pts_2d: np.ndarray) -> np.ndarray:
        """
        Map pixel coordinates (u_i, v_i) to normalized image plane coordinates (x_i, y_i):
            x_i = (u_i - c_x) / f_x
            y_i = (v_i - c_y) / f_y

        Args:
            pts_2d: Array of shape (N, 2)

        Returns:
            Normalized coordinates of shape (N, 2)
        """
        norm_pts = np.zeros_like(pts_2d, dtype=np.float64)
        norm_pts[:, 0] = (pts_2d[:, 0] - self.cx) / self.fx
        norm_pts[:, 1] = (pts_2d[:, 1] - self.cy) / self.fy
        return norm_pts

    def compute_fov_margin(self,
                            z: float,
                            delta_x: float,
                            delta_y: float,
                            img_width: int,
                            img_height: int) -> Tuple[float, float, float]:
        """
        Compute analytical FOV margin metric Phi(Z) for the outer target:
            Phi_x(Z, Delta X) = 1 - (2 * f_x / (W_img * Z)) * (W_out / 2 + |Delta X|)
            Phi_y(Z, Delta Y) = 1 - (2 * f_y / (H_img * Z)) * (H_out / 2 + |Delta Y|)
            Phi(Z) = min(Phi_x, Phi_y)

        Returns:
            (phi, phi_x, phi_y)
        """
        z_safe = max(0.01, float(z))
        phi_x = 1.0 - (2.0 * self.fx / (float(img_width) * z_safe)) * (self.outer_size_m / 2.0 + abs(delta_x))
        phi_y = 1.0 - (2.0 * self.fy / (float(img_height) * z_safe)) * (self.outer_size_m / 2.0 + abs(delta_y))
        phi = min(phi_x, phi_y)
        return float(phi), float(phi_x), float(phi_y)

    def detect(self, image: np.ndarray, annotate: bool = True) -> Dict[str, Any]:
        """
        Detect docking features in the given image.
        Supports simultaneous outer collar and inner micro-target extraction.

        Returns:
            Dictionary containing feature coordinates, normalized coordinates,
            metric depths, FOV margins, and PnP poses.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            annotated = image.copy()
            img_h, img_w = image.shape[:2]
        else:
            gray = image
            annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            img_h, img_w = gray.shape[:2]

        # 1. Detect Inner ArUco Micro-Target
        inner_res = self._detect_inner_aruco(gray, annotated if annotate else None)

        # 2. Detect Outer Collar Target
        outer_res = self._detect_outer_collar(gray, annotated if annotate else None, inner_corners=inner_res.get('features_2d'))

        # Determine overall detection state
        has_outer = outer_res['detected']
        has_inner = inner_res['detected']
        detected = has_outer or has_inner

        # Primary depth and pose recovery
        rvec = None
        tvec = None
        depth_m = 0.0
        delta_x = 0.0
        delta_y = 0.0
        reproj_error = 999.0

        now_t = time.time()
        # Terminal proximity dropout bridge: if inner was tracked at close standoff (Z < 160 mm)
        # and dropped out for < 500 ms, hold the inner pose to avoid spurious outer jumps
        can_bridge_inner = (
            not has_inner
            and (now_t - self.last_inner_time) < 0.50
            and self.last_inner_tvec is not None
            and float(self.last_inner_tvec[2, 0]) < 0.160
        )

        pose_stale = False
        pose_age_s = 0.0
        if has_inner:
            tvec_cand = inner_res['tvec']
            is_z_spike = (
                tvec_cand is not None
                and self.last_inner_tvec is not None
                and (now_t - self.last_inner_time) < 0.15
                and abs(float(tvec_cand[2, 0]) - float(self.last_inner_tvec[2, 0]))
                / max(float(self.last_inner_tvec[2, 0]), 0.020) > 0.05
            )
            if is_z_spike and self._z_spike_count < 1:
                self._z_spike_count += 1
                rvec = self.last_inner_rvec
                tvec = self.last_inner_tvec
                depth_m = float(tvec[2, 0])
                delta_x = float(tvec[0, 0])
                delta_y = float(tvec[1, 0])
                reproj_error = 0.8
                pose_stale = True
                pose_age_s = now_t - self.last_inner_time
                inner_res = {
                    'detected': True,
                    'features_2d': self.last_inner_features_2d,
                    'features_norm': self.last_inner_features_norm,
                    'features_depth': self.last_inner_features_depth,
                    'rvec': rvec,
                    'tvec': tvec,
                    'reprojection_error': reproj_error,
                    'R_board': None,
                    'board_span_m': 0.0,
                    'board_detections': [],
                }
            else:
                self._z_spike_count = 0
                rvec = inner_res['rvec']
                tvec = tvec_cand
                self.last_inner_tvec = tvec.copy() if tvec is not None else None
                self.last_inner_rvec = rvec.copy() if rvec is not None else None
                self.last_inner_features_2d = inner_res['features_2d'].copy() if inner_res.get('features_2d') is not None else None
                self.last_inner_features_norm = inner_res['features_norm'].copy() if inner_res.get('features_norm') is not None else None
                self.last_inner_features_depth = inner_res['features_depth'].copy() if inner_res.get('features_depth') is not None else None
                self.last_inner_time = now_t
                depth_m = float(tvec[2, 0]) if tvec is not None else 0.065
                delta_x = float(tvec[0, 0]) if tvec is not None else 0.0
                delta_y = float(tvec[1, 0]) if tvec is not None else 0.0
                reproj_error = inner_res['reprojection_error']
        elif can_bridge_inner:
            rvec = self.last_inner_rvec
            tvec = self.last_inner_tvec
            depth_m = float(tvec[2, 0]) if tvec is not None else 0.065
            delta_x = float(tvec[0, 0]) if tvec is not None else 0.0
            delta_y = float(tvec[1, 0]) if tvec is not None else 0.0
            has_inner = True
            detected = True
            reproj_error = 0.8
            # Re-used pose: tell the controller so it stops rather than steering on it
            pose_stale = True
            pose_age_s = now_t - self.last_inner_time
            # Populate inner_res with bridged representations so downstream nodes receive valid arrays
            inner_res = {
                'detected': True,
                'features_2d': self.last_inner_features_2d,
                'features_norm': self.last_inner_features_norm,
                'features_depth': self.last_inner_features_depth,
                'rvec': rvec,
                'tvec': tvec,
                'reprojection_error': reproj_error
            }
        elif has_outer:
            rvec = outer_res['rvec']
            tvec = outer_res['tvec']
            depth_m = float(tvec[2, 0]) if tvec is not None else 0.50
            delta_x = float(tvec[0, 0]) if tvec is not None else 0.0
            delta_y = float(tvec[1, 0]) if tvec is not None else 0.0
            reproj_error = outer_res['reprojection_error']

        # Metric Distance Vector in mm: camera frame [Right (+X), Down (+Y), Forward (+Z)]
        dist_x_mm = float(delta_x * 1000.0)
        dist_y_mm = float(delta_y * 1000.0)
        dist_z_mm = float(depth_m * 1000.0)
        dist_3d_mm = float(np.sqrt(dist_x_mm ** 2 + dist_y_mm ** 2 + dist_z_mm ** 2))
        distance_vec_mm = np.array([dist_x_mm, dist_y_mm, dist_z_mm], dtype=np.float64)

        # Rotation matrix from target frame to camera frame (C_Lc)
        R_mat = np.eye(3, dtype=np.float64)
        if rvec is not None:
            R_mat, _ = cv2.Rodrigues(rvec)

        # 3. Compute Analytical FOV Margin Metric Phi(Z)
        phi_fov, phi_x, phi_y = self.compute_fov_margin(
            z=depth_m if depth_m > 0 else 0.30,
            delta_x=delta_x,
            delta_y=delta_y,
            img_width=img_w,
            img_height=img_h
        )
        fov_truncated = (phi_fov <= 0.0)

        # Update tracking confidence
        if detected:
            if reproj_error < 1.0:
                self.tracking_confidence = min(1.0, self.tracking_confidence + 0.1)
            elif reproj_error < 2.5:
                self.tracking_confidence = min(1.0, self.tracking_confidence + 0.05)
            else:
                self.tracking_confidence = max(0.3, self.tracking_confidence - 0.05)
        else:
            self.tracking_confidence = max(0.0, self.tracking_confidence - 0.1)

        # Primary features for backward compatibility
        prim_features_2d = None
        prim_depths = None
        prim_norm = None

        if has_outer and not fov_truncated and outer_res.get('features_2d') is not None:
            prim_features_2d = outer_res['features_2d']
            prim_depths = outer_res['features_depth']
            prim_norm = outer_res['features_norm']
        elif has_inner and inner_res.get('features_2d') is not None:
            prim_features_2d = inner_res['features_2d']
            prim_depths = inner_res['features_depth']
            prim_norm = inner_res['features_norm']
        elif has_outer and outer_res.get('features_2d') is not None:
            prim_features_2d = outer_res['features_2d']
            prim_depths = outer_res['features_depth']
            prim_norm = outer_res['features_norm']

        # HUD Annotation Overlays (only if annotate=True)
        if annotate:
            self._render_hud_annotations(
                annotated, has_outer, has_inner, outer_res, inner_res,
                phi_fov, depth_m, fov_truncated, reproj_error,
                dist_x_mm=dist_x_mm, dist_y_mm=dist_y_mm, dist_z_mm=dist_z_mm, dist_3d_mm=dist_3d_mm
            )

        return {
            'detected': detected,
            'outer_detected': has_outer,
            'inner_detected': has_inner,
            # Distance Vector in mm
            'dist_x_mm': dist_x_mm,
            'dist_y_mm': dist_y_mm,
            'dist_z_mm': dist_z_mm,
            'dist_3d_mm': dist_3d_mm,
            'distance_vec_mm': distance_vec_mm,
            'distance_vector_mm': distance_vec_mm,
            # Features
            'features_2d': prim_features_2d,
            'features_norm': prim_norm,
            'features_depth': prim_depths,
            'features_2d_out': outer_res.get('features_2d'),
            'features_norm_out': outer_res.get('features_norm'),
            'features_depth_out': outer_res.get('features_depth'),
            'features_2d_in': inner_res.get('features_2d'),
            'features_norm_in': inner_res.get('features_norm'),
            'features_depth_in': inner_res.get('features_depth'),
            # Pose & Depth
            'standoff_z': depth_m,
            'depth_m': depth_m,
            'rvec': rvec,
            'tvec': tvec,
            'R_mat': R_mat,
            'C_Lc': R_mat,
            # Per-scale attitude for relative-yaw estimation. The circular outer ring is excluded:
            # an ellipse cannot tell +yaw from -yaw, only the square collar's corners can.
            'R_mat_in': cv2.Rodrigues(inner_res['rvec'])[0] if has_inner and inner_res.get('rvec') is not None else None,
            'R_mat_board': inner_res.get('R_board') if has_inner else None,
            'board_span_m': inner_res.get('board_span_m', 0.0) if has_inner else 0.0,
            'board_detections': inner_res.get('board_detections', []) if has_inner else [],
            'R_mat_out': (cv2.Rodrigues(outer_res['rvec'])[0]
                          if has_outer and outer_res.get('rvec') is not None and not outer_res.get('is_circular', False)
                          else None),
            'pose_stale': pose_stale,
            'pose_age_s': pose_age_s,
            'delta_x': delta_x,
            'delta_y': delta_y,
            # FOV Metrics
            'phi_fov': phi_fov,
            'phi_x': phi_x,
            'phi_y': phi_y,
            'fov_truncated': fov_truncated,
            # Confidence & HUD
            'confidence': self.tracking_confidence,
            'reprojection_error': reproj_error,
            'annotated_frame': annotated
        }

    def _detect_inner_aruco(self, gray: np.ndarray, annotated: np.ndarray) -> Dict[str, Any]:
        """Detect inner ArUco micro-target corners and solve PnP (with CLAHE dark-room shadow recovery)."""
        corners, ids = None, None
        try:
            if self.detector is not None:
                corners, ids, _ = self.detector.detectMarkers(gray)
            elif hasattr(cv2, 'aruco') and hasattr(cv2.aruco, 'detectMarkers'):
                corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        except Exception:
            pass

        # Dark-room single-light illumination recovery: if the target is lit in a dark room and
        # petal/collar shadow hides the top QR (ID 10) or dims the central tag (< 5 markers found),
        # run a local-contrast CLAHE pass and merge any additional valid markers.
        found_ids = set(int(x) for x in ids.flatten()) if (ids is not None and len(ids) > 0) else set()
        if self._clahe is not None and (self.target_id not in found_ids or len(found_ids) < 5):
            try:
                gray_eq = self._clahe.apply(gray)
                if self.detector is not None:
                    c_eq, i_eq, _ = self.detector.detectMarkers(gray_eq)
                elif hasattr(cv2, 'aruco') and hasattr(cv2.aruco, 'detectMarkers'):
                    c_eq, i_eq, _ = cv2.aruco.detectMarkers(gray_eq, self.aruco_dict, parameters=self.aruco_params)
                else:
                    c_eq, i_eq = None, None
                if i_eq is not None and len(i_eq) > 0:
                    if ids is None or len(ids) == 0:
                        corners, ids = c_eq, i_eq
                    else:
                        c_list = list(corners)
                        i_list = [int(x) for x in ids.flatten()]
                        for ce, ie in zip(c_eq, i_eq.flatten()):
                            m_id = int(ie)
                            if m_id not in found_ids and m_id in (self.target_id, 0, 10, 11, 12, 13):
                                c_list.append(ce)
                                i_list.append(m_id)
                                found_ids.add(m_id)
                        corners = tuple(c_list)
                        ids = np.array(i_list, dtype=np.int32).reshape(-1, 1)
            except Exception:
                pass

        if ids is None or len(ids) == 0:
            return {'detected': False, 'features_2d': None, 'features_norm': None,
                    'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        # Select ONLY the configured central target ID (or ID 0 fallback if target_id not present).
        # Never fall back to arbitrary marker IDs (others[0]): with errorCorrectionRate > 0, a
        # partially occluded 8 mm peripheral tag or background square can decode to a random ID
        # and masquerade as the 20 mm central tag (causing 16 mm lateral jumps or 1 m depth spikes).
        target_idx = -1
        for i, m_id in enumerate(ids.flatten()):
            if int(m_id) == self.target_id:
                target_idx = i
                break
        if target_idx == -1:
            for i, m_id in enumerate(ids.flatten()):
                if int(m_id) == 0:
                    target_idx = i
                    break
        if target_idx == -1:
            return {'detected': False, 'features_2d': None, 'features_norm': None,
                    'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        pts_2d = np.ascontiguousarray(corners[target_idx].reshape(4, 2), dtype=np.float32)
        s_in = float(np.mean([np.linalg.norm(pts_2d[(k + 1) % 4] - pts_2d[k]) for k in range(4)]))
        if s_in < 10.0:
            return {'detected': False, 'features_2d': None, 'features_norm': None,
                    'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        # Size sanity check against any detected peripheral board tags (10..13):
        # the 20 mm central tag must be significantly larger than any 8-12 mm peripheral tag.
        for i, m_id in enumerate(ids.flatten()):
            if i != target_idx and int(m_id) in (10, 11, 12, 13):
                c_b = corners[i].reshape(4, 2)
                s_b = float(np.mean([np.linalg.norm(c_b[(k + 1) % 4] - c_b[k]) for k in range(4)]))
                if s_b > 0.78 * s_in:
                    return {'detected': False, 'features_2d': None, 'features_norm': None,
                            'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        # Solve metric pose and attitude via projective homography keystone decomposition.
        # Unlike SOLVEPNP_IPPE (which splits any ~1% uncalibrated fx/fy or paper aspect stretch
        # into two fake +/-8 to 10 deg foreshortening roots and flips the yaw/pitch sign),
        # the projective vanishing row (H[2,0], H[2,1]) comes purely from 1st-order perspective
        # convergence, has a unique sign, and is invariant to uniform aspect stretch.
        proj_pose = self._solve_projective_pose(self.obj_points_in[:, :2], pts_2d)
        if proj_pose is not None:
            R_mat, rvec, tvec, r31_in, r32_in, roll_in = proj_pose
            success = True
        else:
            success = False
            r31_in, r32_in, roll_in = 0.0, 0.0, 0.0
            try:
                if hasattr(cv2, "solvePnPGeneric") and hasattr(cv2, "SOLVEPNP_IPPE"):
                    n_sol, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                        self.obj_points_in, pts_2d, self.camera_matrix, self.dist_coeffs,
                        flags=cv2.SOLVEPNP_IPPE
                    )
                    if n_sol and n_sol > 0:
                        rvec, tvec = self._select_planar_solution(rvecs, tvecs, errs)
                        R_mat, _ = cv2.Rodrigues(rvec)
                        success = True
            except Exception:
                success = False
            if not success:
                try:
                    success, rvec, tvec = cv2.solvePnP(
                        self.obj_points_in, pts_2d, self.camera_matrix, self.dist_coeffs,
                        flags=cv2.SOLVEPNP_ITERATIVE
                    )
                    if success:
                        R_mat, _ = cv2.Rodrigues(rvec)
                except Exception:
                    success = False

        if not success or tvec is None or float(tvec[2, 0]) <= 0.020 or float(tvec[2, 0]) > 0.450:
            return {'detected': False, 'features_2d': None, 'features_norm': None,
                    'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        pts_3d_cam = (R_mat @ self.obj_points_in.T).T + tvec.T
        depths = pts_3d_cam[:, 2]

        try:
            projected, _ = cv2.projectPoints(self.obj_points_in, rvec, tvec, self.camera_matrix, self.dist_coeffs)
            reproj_err = float(np.mean(np.linalg.norm(pts_2d - projected.reshape(4, 2), axis=1)))
        except Exception:
            reproj_err = 0.5

        features_norm = self.compute_normalized_features(pts_2d)
        R_board, board_span, board_dets = self._solve_board_pose(
            corners, ids, pts_2d, r31_in=r31_in, r32_in=r32_in, roll_in=roll_in
        )

        return {
            'detected': True,
            'features_2d': pts_2d,
            'features_norm': features_norm,
            'features_depth': depths,
            'rvec': rvec,
            'tvec': tvec,
            'reprojection_error': reproj_err,
            'R_board': R_board,
            'board_span_m': board_span,
            'board_detections': board_dets,
        }

    def _solve_projective_pose(self, obj_xy: np.ndarray, img_uv: np.ndarray):
        """
        Recover 3D rotation matrix R, rvec, tvec, and projective tilt (r31, r32, roll_rad)
        from coplanar object points obj_xy (N, 2) and image points img_uv (N, 2) using the
        projective keystone row (H[2, 0], H[2, 1]) of the planar homography.
        """
        try:
            xy_norm = cv2.undistortPoints(
                np.ascontiguousarray(img_uv, dtype=np.float64).reshape(-1, 1, 2),
                self.camera_matrix,
                self.dist_coeffs
            ).reshape(-1, 2)
            H, _ = cv2.findHomography(np.ascontiguousarray(obj_xy, dtype=np.float64), xy_norm, method=0)
            if H is None or abs(float(H[2, 2])) < 1e-9:
                return None
            H = H / float(H[2, 2])
            n0 = float(np.linalg.norm(H[:, 0]))
            n1 = float(np.linalg.norm(H[:, 1]))
            if n0 < 1e-6 or n1 < 1e-6:
                return None
            tz = 1.0 / (0.5 * (n0 + n1))
            tx = float(H[0, 2]) * tz
            ty = float(H[1, 2]) * tz
            r31 = float(np.clip(H[2, 0] * tz, -0.95, 0.95))
            r32 = float(np.clip(H[2, 1] * tz, -0.95, 0.95))
            u0 = H[:2, 0] / max(float(np.linalg.norm(H[:2, 0])), 1e-6)
            u1 = H[:2, 1] / max(float(np.linalg.norm(H[:2, 1])), 1e-6)
            roll_rad = float(np.arctan2(u0[1] - u1[0], u0[0] + u1[1]))
            R = self._build_rotation_from_r3(r31, r32, roll_rad)
            rvec, _ = cv2.Rodrigues(R)
            tvec = np.array([[tx], [ty], [tz]], dtype=np.float64)
            return R, rvec, tvec, r31, r32, roll_rad
        except Exception:
            return None

    @staticmethod
    def _build_rotation_from_r3(r31: float, r32: float, roll_rad: float) -> np.ndarray:
        """Construct an exact SO(3) rotation matrix from row 3 components (r31, r32) and roll_rad."""
        cr, sr = float(np.cos(roll_rad)), float(np.sin(roll_rad))
        c1 = float(np.sqrt(max(1e-6, 1.0 - r31 * r31)))
        c2 = float(np.sqrt(max(1e-6, 1.0 - r32 * r32)))
        r1 = np.array([cr * c1, sr * c1, r31], dtype=np.float64)
        r1 /= np.linalg.norm(r1)
        r2_raw = np.array([-sr * c2, cr * c2, r32], dtype=np.float64)
        r3 = np.cross(r1, r2_raw)
        if r3[2] < 0.0:
            r3 = -r3
        r3 /= np.linalg.norm(r3)
        r2 = np.cross(r3, r1)
        return np.column_stack([r1, r2, r3])

    def _homog_reproj_err_px(self, obj_xy: np.ndarray, img_uv: np.ndarray) -> float:
        """Max planar-homography pixel residual in distorted-focal scale (aspect-stretch invariant)."""
        xy_norm = cv2.undistortPoints(
            np.ascontiguousarray(img_uv, dtype=np.float64).reshape(-1, 1, 2),
            self.camera_matrix,
            self.dist_coeffs,
        ).reshape(-1, 2)
        H, _ = cv2.findHomography(np.ascontiguousarray(obj_xy, dtype=np.float64), xy_norm, method=0)
        if H is None or abs(float(H[2, 2])) < 1e-9:
            return float("inf")
        pts_h = np.column_stack([obj_xy, np.ones(len(obj_xy), dtype=np.float64)]) @ H.T
        if np.any(np.abs(pts_h[:, 2]) < 1e-6):
            return float("inf")
        pred_norm = pts_h[:, :2] / pts_h[:, 2:3]
        fx = float(self.camera_matrix[0, 0])
        fy = float(self.camera_matrix[1, 1])
        diff_px = (pred_norm - xy_norm) * np.array([fx, fy], dtype=np.float64)
        return float(np.max(np.linalg.norm(diff_px, axis=1)))

    def _solve_board_pose(
        self,
        corners,
        ids,
        inner_pts_2d: np.ndarray,
        r31_in: float = 0.0,
        r32_in: float = 0.0,
        roll_in: float = 0.0
    ):
        """
        Attitude from the inner 20 mm tag + validated peripheral board tags (IDs 10-13).
        Validates each peripheral tag's size ratio, radial distance, top-edge orientation,
        and relative quadrant/cardinal direction against the central 20 mm tag, and uses
        symmetric pair projective homographies so petal occlusion of 1-2 tags never causes
        a radial-scale attitude jump or sign flip. Returns (R, span_m, board_detections).
        """
        if inner_pts_2d is None or len(inner_pts_2d) != 4 or ids is None:
            return None, 0.0, []

        inner_center = np.mean(inner_pts_2d, axis=0)
        s_in = float(np.mean([np.linalg.norm(inner_pts_2d[(k + 1) % 4] - inner_pts_2d[k]) for k in range(4)]))
        if s_in < 10.0:
            return None, 0.0, []

        v_top_in = inner_pts_2d[1] - inner_pts_2d[0]
        v_left_in = inner_pts_2d[3] - inner_pts_2d[0]
        u_x = v_top_in / max(float(np.linalg.norm(v_top_in)), 1e-6)
        u_y = v_left_in / max(float(np.linalg.norm(v_left_in)), 1e-6)

        active_board_ids = self.board_ids_cardinal
        active_marker_m = 0.008

        # Auto-detect cardinal vs diagonal board layout in the central tag's 2D coordinate frame
        for c, m in zip(corners, ids.flatten()):
            m = int(m)
            if m in (10, 11, 12, 13):
                c_pts = c.reshape(4, 2)
                s_m = float(np.mean([np.linalg.norm(c_pts[(k + 1) % 4] - c_pts[k]) for k in range(4)]))
                if not (0.25 <= s_m / s_in <= 0.72):
                    continue
                diff = np.mean(c_pts, axis=0) - inner_center
                px, py = abs(float(diff @ u_x)), abs(float(diff @ u_y))
                if m in (10, 12):
                    active_board_ids = self.board_ids_cardinal if px < 0.45 * max(py, 1e-3) else self.board_ids_diagonal
                else:
                    active_board_ids = self.board_ids_cardinal if py < 0.45 * max(px, 1e-3) else self.board_ids_diagonal
                break

        h_b = active_marker_m / 2.0
        board_detections = []
        valid_by_id = {}

        for c, m in zip(corners, ids.flatten()):
            m = int(m)
            if m not in active_board_ids or m in valid_by_id:
                continue
            c_pts = np.ascontiguousarray(c.reshape(4, 2), dtype=np.float32)
            s_m = float(np.mean([np.linalg.norm(c_pts[(k + 1) % 4] - c_pts[k]) for k in range(4)]))
            if not (0.25 <= s_m / s_in <= 0.72):
                continue
            c_center = np.mean(c_pts, axis=0)
            diff = c_center - inner_center
            dist_m = float(np.linalg.norm(diff))
            if not (0.45 <= dist_m / s_in <= 1.65):
                continue
            # Verify top-edge orientation matches the coplanar central tag (cos >= 0.85 ~ 31 deg)
            v_top_m = c_pts[1] - c_pts[0]
            u_top_m = v_top_m / max(float(np.linalg.norm(v_top_m)), 1e-6)
            if float(np.dot(u_top_m, u_x)) < 0.85:
                continue
            # Verify 2D position direction from central tag matches expected layout coordinates (cx, cy)
            cx, cy = active_board_ids[m]
            dir_2d = np.array([float(diff @ u_x), float(diff @ u_y)], dtype=np.float64)
            dir_2d /= max(float(np.linalg.norm(dir_2d)), 1e-6)
            dir_exp = np.array([cx, cy], dtype=np.float64)
            dir_exp /= max(float(np.linalg.norm(dir_exp)), 1e-6)
            if float(np.dot(dir_2d, dir_exp)) < 0.80:
                continue

            valid_by_id[m] = c_pts
            board_detections.append((m, c_pts))

        if not valid_by_id:
            return None, 0.0, board_detections

        r31, r32 = float(r31_in), float(r32_in)
        span_m = 0.020

        obj_in = np.asarray(self.obj_points_in[:, :2], dtype=np.float64)
        uv_in = np.asarray(inner_pts_2d, dtype=np.float64)
        obj_comb = [obj_in]
        uv_comb = [uv_in]
        has_horiz_board = False
        has_vert_board = False

        for pair_idx, pair_ids in enumerate(((11, 13), (10, 12))):
            present = [m for m in pair_ids if m in valid_by_id]
            if len(present) == 2:
                obj_p, uv_p = [], []
                for m in pair_ids:
                    cx, cy = active_board_ids[m]
                    obj_p += [[cx - h_b, cy - h_b], [cx + h_b, cy - h_b], [cx + h_b, cy + h_b], [cx - h_b, cy + h_b]]
                    uv_p += list(valid_by_id[m])
                obj_p_arr = np.asarray(obj_p, dtype=np.float64)
                uv_p_arr = np.asarray(uv_p, dtype=np.float64)
                cand_obj = np.vstack([obj_in, obj_p_arr])
                cand_uv = np.vstack([uv_in, uv_p_arr])
                if self._homog_reproj_err_px(cand_obj, cand_uv) <= 4.0:
                    obj_comb.append(obj_p_arr)
                    uv_comb.append(uv_p_arr)
                    if pair_idx == 0:
                        has_horiz_board = True
                    else:
                        has_vert_board = True
            elif len(present) == 1 and len(valid_by_id) >= 3:
                # 3 QRs visible, 1 Hidden (e.g. Top QR ID 10 occluded in dark room while 11, 12, 13
                # are visible): fuse the remaining validated tag (e.g. ID 12) under a tight 3.0 px
                # homography consistency gate so vertical/horizontal lever arm is not lost.
                m = present[0]
                cx, cy = active_board_ids[m]
                obj_s = np.asarray(
                    [[cx - h_b, cy - h_b], [cx + h_b, cy - h_b], [cx + h_b, cy + h_b], [cx - h_b, cy + h_b]],
                    dtype=np.float64,
                )
                uv_s = np.asarray(valid_by_id[m], dtype=np.float64)
                cand_obj = np.vstack(obj_comb + [obj_s])
                cand_uv = np.vstack(uv_comb + [uv_s])
                if self._homog_reproj_err_px(cand_obj, cand_uv) <= 3.0:
                    obj_comb.append(obj_s)
                    uv_comb.append(uv_s)
                    if pair_idx == 0:
                        has_horiz_board = True
                    else:
                        has_vert_board = True

        if len(obj_comb) > 1:
            # Solve coplanar homography jointly with central 20 mm tag ID 1 (raises Y/X lever arm
            # from 8 mm to 20-40 mm while preserving planar aspect-stretch invariance).
            res_board = self._solve_projective_pose(np.vstack(obj_comb), np.vstack(uv_comb))
            if res_board is not None:
                if has_horiz_board:
                    r31 = float(res_board[3])
                if has_vert_board:
                    r32 = float(res_board[4])
                else:
                    # Without a vertical outer tag, damp inner-tag r32 so single-light halation
                    # in a dark room cannot fabricate an 8-10 deg pitch bias.
                    r32 = 0.35 * float(r32_in)
                span_m = 0.040 if (has_horiz_board and has_vert_board) else 0.032

        R_board = self._build_rotation_from_r3(r31, r32, roll_in)
        return R_board, float(span_m), board_detections

    def _select_planar_solution(
        self, rvecs, tvecs, errs, err_ratio_thresh: float = 1.22
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resolve the planar-PnP two-fold ambiguity. Take the lower reprojection error when it
        is clearly better (> err_ratio_thresh); otherwise take the solution closest in rotation
        to the previous frame, or, with no history, the lower reprojection error solution.
        """
        if len(rvecs) == 1:
            return rvecs[0], tvecs[0]
        e = np.asarray(errs, dtype=np.float64).reshape(-1) if errs is not None else np.zeros(len(rvecs))
        order = np.argsort(e)
        i0, i1 = int(order[0]), int(order[1])
        if e[i1] > err_ratio_thresh * max(e[i0], 1e-6):
            return rvecs[i0], tvecs[i0]

        def tilt_from(rv, R_ref):
            R, _ = cv2.Rodrigues(rv)
            M = R_ref.T @ R
            return float(np.arccos(np.clip((np.trace(M) - 1.0) / 2.0, -1.0, 1.0)))

        if self.last_inner_rvec is not None:
            R_ref, _ = cv2.Rodrigues(self.last_inner_rvec)
            best = min((i0, i1), key=lambda k: tilt_from(rvecs[k], R_ref))
            return rvecs[best], tvecs[best]
        return rvecs[i0], tvecs[i0]

    def _detect_outer_collar(self,
                             gray: np.ndarray,
                             annotated: np.ndarray,
                             inner_corners: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Detect outer docking target and solve PnP.
        Supports:
        1. ISS Standardized Circular Docking Target (IDSS/NDS compliant):
           Detects outer peripheral ring, fits ellipse, extracts 4 cardinal points
           (Zenith, Starboard, Nadir, Port) aligned with roll orientation, refines with subpixel precision.
        2. Square Fiducial Collar:
           Detects quad corners and aligns via quadrant ordering.
        """
        # Otsu thresholding with fallback for indoor lighting robustness
        try:
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        except Exception:
            _, thresh = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        img_h, img_w = gray.shape[:2]
        min_target_area = (img_w * img_h) * 0.003  # At least 0.3% of frame

        candidate_circ = []
        candidate_quads = []

        in_center = np.mean(inner_corners, axis=0) if inner_corners is not None and len(inner_corners) == 4 else None
        in_width = np.linalg.norm(inner_corners[1] - inner_corners[0]) if in_center is not None else None
        expected_outer_d = in_width * (self.outer_size_m / self.inner_size_m) if in_width is not None else None
        if in_center is None:
            return {'detected': False, 'is_circular': False, 'features_2d': None, 'features_norm': None,
                    'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_target_area:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri == 0:
                continue
            circ = 4.0 * np.pi * area / (peri * peri)

            # Check circular target candidate
            if circ > 0.15 and len(cnt) >= 5:
                try:
                    ell = cv2.fitEllipse(cnt)
                except cv2.error:
                    continue
                (cx, cy), (ax1, ax2), ell_ang = ell
                avg_d = (ax1 + ax2) / 2.0
                ax_ratio = min(ax1, ax2) / max(ax1, ax2) if max(ax1, ax2) > 0 else 0.0

                if ax_ratio >= 0.50:  # Valid circle under perspective up to 60 deg tilt
                    if in_center is not None and expected_outer_d is not None and expected_outer_d > 0:
                        dist_c = float(np.linalg.norm(np.array([cx, cy]) - in_center))
                        diam_err = abs(avg_d - expected_outer_d) / expected_outer_d
                        # Prioritize candidates centered on inner marker with ~5x diameter
                        if dist_c < in_width * 1.5 and diam_err < 0.45:
                            score = dist_c + 100.0 * diam_err
                            candidate_circ.append((score, ell, cnt))

            # Check quad target candidate (must also be coaxial with inner marker)
            approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                q_pts = approx.reshape(4, 2).astype(np.float32)
                q_center = np.mean(q_pts, axis=0)
                q_width = float(np.mean([np.linalg.norm(q_pts[(k + 1) % 4] - q_pts[k]) for k in range(4)]))
                if (expected_outer_d is not None and expected_outer_d > 0
                        and float(np.linalg.norm(q_center - in_center)) < in_width * 1.5
                        and abs(q_width - expected_outer_d) / expected_outer_d < 0.45):
                    candidate_quads.append((area, q_pts))

        is_circular = False
        ordered_points = None
        obj_pts_to_use = self.obj_points_out

        if candidate_circ and (self.target_type in ["circular", "iss", "idss", "hierarchical"] or not candidate_quads):
            candidate_circ.sort(key=lambda x: x[0])  # Sort by best co-axial score (ascending)
            best_score, ell, cnt = candidate_circ[0]
            (cx, cy), (ax1, ax2), ell_angle = ell

            # Determine roll orientation
            if inner_corners is not None and len(inner_corners) == 4:
                vx = inner_corners[1, 0] - inner_corners[0, 0]
                vy = inner_corners[1, 1] - inner_corners[0, 1]
                roll_rad = np.arctan2(vy, vx)
            else:
                roll_rad = np.radians(ell_angle)

            u_right = np.array([np.cos(roll_rad), np.sin(roll_rad)])
            # Orthogonal up vector in image coords (+x right, +y down): u_right . u_up == 0
            u_up = np.array([np.sin(roll_rad), -np.cos(roll_rad)])

            # Ellipse radius along each cardinal direction. The previous code always put the
            # MAJOR axis on the starboard/port line and the minor axis on zenith/nadir, which
            # turned any perspective foreshortening (e.g. yaw) into a fake vertical squash.
            th = np.radians(ell_angle)
            e1 = np.array([np.cos(th), np.sin(th)])
            e2 = np.array([-np.sin(th), np.cos(th)])
            a1, a2 = max(ax1 / 2.0, 1e-6), max(ax2 / 2.0, 1e-6)

            def ell_radius(d):
                return 1.0 / np.sqrt((d @ e1) ** 2 / a1 ** 2 + (d @ e2) ** 2 / a2 ** 2)

            rx = ell_radius(u_right)
            ry = ell_radius(u_up)

            p_zenith = np.array([cx, cy]) + ry * u_up
            p_starboard = np.array([cx, cy]) + rx * u_right
            p_nadir = np.array([cx, cy]) - ry * u_up
            p_port = np.array([cx, cy]) - rx * u_right

            raw_pts = np.array([p_zenith, p_starboard, p_nadir, p_port], dtype=np.float32)
            try:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.005)
                ordered_points = cv2.cornerSubPix(gray, raw_pts.copy(), (5, 5), (-1, -1), criteria)
            except Exception:
                ordered_points = raw_pts

            obj_pts_to_use = self.obj_points_out_circ
            is_circular = True

        elif candidate_quads:
            candidate_quads.sort(key=lambda x: x[0], reverse=True)
            raw_corners = candidate_quads[0][1]
            try:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.005)
                refined_corners = cv2.cornerSubPix(gray, raw_corners.copy(), (5, 5), (-1, -1), criteria)
            except Exception:
                refined_corners = raw_corners
            ordered_points = self._order_quad_corners(refined_corners, inner_corners)
            obj_pts_to_use = self.obj_points_out_sq

        if ordered_points is None:
            return {'detected': False, 'is_circular': False, 'features_2d': None, 'features_norm': None,
                    'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        # Solve PnP for outer target
        success = False
        rvec, tvec = None, None
        try:
            success, rvec, tvec = cv2.solvePnP(
                obj_pts_to_use, ordered_points, self.camera_matrix, self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        except Exception:
            success = False

        if not success or tvec is None or float(tvec[2, 0]) <= 0.030 or float(tvec[2, 0]) > 0.350:
            return {'detected': False, 'is_circular': False, 'features_2d': None, 'features_norm': None,
                    'features_depth': None, 'rvec': None, 'tvec': None, 'reprojection_error': 999.0}

        R_mat, _ = cv2.Rodrigues(rvec)
        pts_3d_cam = (R_mat @ obj_pts_to_use.T).T + tvec.T
        depths = pts_3d_cam[:, 2]

        try:
            projected, _ = cv2.projectPoints(obj_pts_to_use, rvec, tvec, self.camera_matrix, self.dist_coeffs)
            reproj_err = float(np.mean(np.linalg.norm(ordered_points - projected.reshape(4, 2), axis=1)))
        except Exception:
            reproj_err = 0.8

        features_norm = self.compute_normalized_features(ordered_points)

        return {
            'detected': True,
            'is_circular': is_circular,
            'features_2d': ordered_points,
            'features_norm': features_norm,
            'features_depth': depths,
            'rvec': rvec,
            'tvec': tvec,
            'reprojection_error': reproj_err
        }

    def _order_quad_corners(self,
                            corners: np.ndarray,
                            inner_corners: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Ensure outer quad corners are ordered:
        [0]: Top-Left, [1]: Top-Right, [2]: Bottom-Right, [3]: Bottom-Left.
        If inner ArUco corners are present, quadrant association provides 100% invariant alignment.
        """
        if inner_corners is not None and len(inner_corners) == 4:
            matched = np.zeros((4, 2), dtype=np.float32)
            used = set()
            for i in range(4):
                in_pt = inner_corners[i]
                dists = [np.linalg.norm(corners[j] - in_pt) if j not in used else 1e9 for j in range(4)]
                best_idx = int(np.argmin(dists))
                used.add(best_idx)
                matched[i] = corners[best_idx]
            return matched

        # Geometric fallback: Order by sum and difference
        pts = np.array(corners, dtype=np.float32)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).flatten()

        tl = pts[np.argmin(s)]
        br = pts[np.argmax(s)]
        tr = pts[np.argmin(diff)]
        bl = pts[np.argmax(diff)]

        return np.array([tl, tr, br, bl], dtype=np.float32)

    def _render_hud_annotations(self,
                                annotated: np.ndarray,
                                has_outer: bool,
                                has_inner: bool,
                                outer_res: Dict[str, Any],
                                inner_res: Dict[str, Any],
                                phi_fov: float,
                                depth_m: float,
                                fov_truncated: bool,
                                reproj_err: float,
                                dist_x_mm: float = 0.0,
                                dist_y_mm: float = 0.0,
                                dist_z_mm: float = 0.0,
                                dist_3d_mm: float = 0.0):
        """Draw diagnostic overlays and feature markers directly onto frame."""
        h, w = annotated.shape[:2]

        # Draw Outer Target (Cyan / Orange)
        if has_outer and outer_res.get('features_2d') is not None:
            pts_out = outer_res['features_2d'].astype(np.int32)
            collar_color = (0, 140, 255) if fov_truncated else (255, 200, 0)
            if outer_res.get('is_circular', False):
                c_outer = np.mean(pts_out, axis=0).astype(np.int32)
                r_outer = int(np.mean(np.linalg.norm(pts_out - c_outer, axis=1)))
                cv2.circle(annotated, tuple(c_outer), r_outer, collar_color, 2, cv2.LINE_AA)
                labels = ["Z", "S", "N", "P"]
                for idx, (u, v) in enumerate(pts_out):
                    cv2.circle(annotated, (u, v), 5, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.putText(annotated, f"O-{labels[idx]}", (u + 6, v - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            else:
                cv2.polylines(annotated, [pts_out], isClosed=True, color=collar_color, thickness=2)
                for idx, (u, v) in enumerate(pts_out):
                    cv2.circle(annotated, (u, v), 5, (0, 255, 255), -1)
                    cv2.putText(annotated, f"O{idx+1}", (u + 6, v - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        # Draw Inner Micro-Target (Green)
        if has_inner and inner_res.get('features_2d') is not None:
            pts_in = inner_res['features_2d'].astype(np.int32)
            cv2.polylines(annotated, [pts_in], isClosed=True, color=(0, 255, 0), thickness=2)
            for idx, (u, v) in enumerate(pts_in):
                cv2.circle(annotated, (u, v), 4, (0, 255, 0), -1)
                cv2.putText(annotated, f"I{idx+1}", (u + 4, v - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 0), 1)

            # Draw Attitude Board Markers (Cyan outline with ID labels)
            board_dets = inner_res.get('board_detections', [])
            for m_id, b_corners in board_dets:
                b_pts = b_corners.astype(np.int32)
                cv2.polylines(annotated, [b_pts], isClosed=True, color=(0, 255, 200), thickness=2)
                for idx, (u, v) in enumerate(b_pts):
                    cv2.circle(annotated, (u, v), 3, (0, 255, 200), -1)
                c_u = int(np.mean(b_pts[:, 0]))
                c_v = int(np.mean(b_pts[:, 1]))
                cv2.putText(annotated, f"ID{m_id}", (c_u - 14, c_v + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 200), 1, cv2.LINE_AA)

        # Draw Distance Vector overlay at top right of frame
        if has_inner or has_outer:
            is_in_dock_band = abs(dist_z_mm - 65.0) <= 18.5
            color_dist = (0, 255, 0) if is_in_dock_band else (0, 220, 255)
            cv2.rectangle(annotated, (w - 380, 5), (w - 10, 52), (15, 15, 15), -1)
            cv2.putText(annotated, f"DIST VEC: [{dist_x_mm:+5.1f}, {dist_y_mm:+5.1f}, {dist_z_mm:5.1f}] mm",
                        (w - 370, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color_dist, 1)
            band_str = " (65+-18.5mm DOCK)" if is_in_dock_band else ""
            cv2.putText(annotated, f"3D RANGE: {dist_3d_mm:5.1f} mm | Z: {dist_z_mm:5.1f} mm{band_str}",
                        (w - 370, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        else:
            # Target NOT in FOV: Prominent visual indication
            cv2.rectangle(annotated, (w - 420, 5), (w - 10, 52), (15, 15, 15), -1)
            cv2.putText(annotated, "TARGET NOT IN FOV",
                        (w - 405, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 140, 255), 2)
            cv2.putText(annotated, "Holding Position | Zero Velocity",
                        (w - 405, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1)
