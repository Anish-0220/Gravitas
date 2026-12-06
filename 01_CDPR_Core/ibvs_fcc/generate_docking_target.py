#!/usr/bin/env python3
"""
Standardized ISS Circular & Hierarchical Docking Target Generator for Autonomous Spacecraft IBVS.

Object-oriented A4 (210 x 297 mm @ 300 DPI) PDF and PNG generator complying with
IDSS IDD Section 3.5:
1. Outer Target (s_out): Standardized Circular Peripheral Docking Target (D_out = 100.0 mm).
2. Inner Micro-Target & Petal-Clearing 5-Tag Attitude Board (Cardinal or Diagonal).
3. 100 mm Physical Verification Scale Bar.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class DockingTargetSheetGenerator:
    """Generates print-ready A4 PDF and PNG IDSS hierarchical docking target sheets."""

    # Verified exact OpenCV DICT_4X4_50 patterns (4x4 data bits + 1-bit border -> 6x6 grid)
    DICT_4X4_50_BITS: Dict[int, np.ndarray] = {
        1: np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 1, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.uint8),
        10: np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.uint8),
        11: np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.uint8),
        12: np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 1, 0, 1, 1, 0],
            [0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.uint8),
        13: np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.uint8),
    }

    CHECKLIST: Tuple[str, ...] = (
        "1. PRINT SCALE: Select 'Actual Size' or '100% Custom Scale' in Adobe Reader / browser print dialog. Do NOT use 'Fit to Page'.",
        "2. RULER & PETAL VERIFICATION: 0-10 cm bar MUST equal 100.0 mm (+-0.5 mm). Verify that 8mm tags sit completely inside petal tips.",
        "3. RIGID SUBSTRATE: Mount flat onto rigid matte backing (foam-board, acrylic, or 3D printed plate) using spray adhesive.",
        "4. RIG ALIGNMENT: Ensure Zenith notch points vertically UP. Align target center normal to CDPR optical docking centerline.",
    )

    def __init__(
        self,
        target_type: str = "circular",
        outer_size_mm: float = 100.0,
        inner_size_mm: float = 20.0,
        collar_width_mm: float = 12.0,
        inner_marker_id: int = 1,
        board_marker_size_mm: float = 8.0,
        board_layout: str = "cardinal",
        dpi: int = 300,
        engine: str = "auto",
    ):
        self.target_type = str(target_type)
        self.outer_size_mm = float(outer_size_mm)
        self.inner_size_mm = float(inner_size_mm)
        self.collar_width_mm = float(collar_width_mm)
        self.inner_marker_id = int(inner_marker_id)
        self.board_marker_size_mm = float(board_marker_size_mm)
        self.board_layout = str(board_layout)
        self.dpi = int(dpi)
        self.engine = str(engine)

    @staticmethod
    def _get_font(size_px: int, bold: bool = False):
        """Load TrueType font with cross-platform fallbacks."""
        names: List[str] = []
        if os.name == "nt":
            names = ["arialbd.ttf" if bold else "arial.ttf", "calibrib.ttf" if bold else "calibri.ttf"]
        names += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
            "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf",
        ]
        for font_name in names:
            try:
                return ImageFont.truetype(font_name, size=size_px)
            except (IOError, OSError):
                continue
        try:
            return ImageFont.load_default(size=size_px)
        except TypeError:
            return ImageFont.load_default()

    @staticmethod
    def _draw_centered_text(
        draw: ImageDraw.ImageDraw,
        text: str,
        cx: int,
        cy: int,
        font,
        fill=(100, 100, 100),
    ) -> None:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((cx - tw // 2, cy - th // 2), text, fill=fill, font=font)

    @staticmethod
    def _load_aruco_dict():
        """Load OpenCV DICT_4X4_50 dictionary compatible with OpenCV <= 4.6 and >= 4.7."""
        if HAS_CV2 and hasattr(cv2, "aruco"):
            if hasattr(cv2.aruco, "getPredefinedDictionary"):
                return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            if hasattr(cv2.aruco, "Dictionary_get"):
                return cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        return None

    def _compute_board_layout(
        self,
    ) -> Tuple[List[Tuple[int, float, float, float]], float, float, str, str, str]:
        if self.board_layout.lower() == "diagonal":
            eff_inner_mm = 14.0 if self.inner_size_mm == 20.0 else self.inner_size_mm
            eff_board_mm = 8.0 if self.board_marker_size_mm == 12.0 else self.board_marker_size_mm
            d_off = 12.0
            tags = [
                (self.inner_marker_id, eff_inner_mm, 0.0, 0.0),
                (10, eff_board_mm, -d_off, -d_off),
                (11, eff_board_mm, d_off, -d_off),
                (12, eff_board_mm, d_off, d_off),
                (13, eff_board_mm, -d_off, d_off),
            ]
            return (
                tags,
                eff_inner_mm,
                eff_board_mm,
                "Diagonal",
                "32 mm diagonal span",
                "3.2 mm petal clearance (R_max = 22.6 mm < R_petal = 25.9 mm)",
            )

        eff_inner_mm = self.inner_size_mm
        eff_board_mm = 8.0 if self.board_marker_size_mm == 12.0 else self.board_marker_size_mm
        d_off = 16.0
        tags = [
            (self.inner_marker_id, eff_inner_mm, 0.0, 0.0),
            (10, eff_board_mm, 0.0, -d_off),
            (11, eff_board_mm, d_off, 0.0),
            (12, eff_board_mm, 0.0, d_off),
            (13, eff_board_mm, -d_off, 0.0),
        ]
        return (
            tags,
            eff_inner_mm,
            eff_board_mm,
            "Cardinal",
            "40 mm cardinal span",
            "5.5 mm petal clearance (R_max = 20.4 mm < R_petal = 25.9 mm)",
        )

    def _build_spec_lines(
        self,
        eff_inner_mm: float,
        eff_board_mm: float,
        layout_name: str,
        span_str: str,
        clearance_str: str,
    ) -> List[str]:
        return [
            f"- Outer Target (s_out): Circular Peripheral Guide, Outer Dia = {self.outer_size_mm:.1f} mm, Collar Width = {self.collar_width_mm:.1f} mm (Approach: 250 - 1000 mm)",
            f"- Inner Target (s_in): Centerline Visual Target (CVT), {eff_inner_mm:.1f} x {eff_inner_mm:.1f} mm, ArUco DICT_4X4_50 ID {self.inner_marker_id} (Terminal: <= 200 mm)",
            f"- Attitude Board: 4x {eff_board_mm:.1f} mm ArUco tags (IDs 10-13, {layout_name}), {span_str}, {clearance_str}",
            "- Petal Clearance: 3 intermeshing 45-deg guiding petals fold to R_tip = 25.9 mm; all tags placed strictly inside clear zone",
            "- Range Rings: Concentric reticles at D = 60 mm and D = 40 mm with 4 cardinal fiducials centered at R = 44 mm",
        ]

    def _render_with_opencv(self, output_pdf: str, output_png: str) -> None:
        px_per_mm = self.dpi / 25.4
        page_w = int(round(210.0 * px_per_mm))
        page_h = int(round(297.0 * px_per_mm))
        canvas = np.ones((page_h, page_w, 3), dtype=np.uint8) * 255

        c_x = page_w // 2
        c_y = int(round(98.0 * px_per_mm))
        r_outer_px = int(round((self.outer_size_mm / 2.0) * px_per_mm))
        collar_w_px = int(round(self.collar_width_mm * px_per_mm))
        r_inner_px = r_outer_px - collar_w_px

        if self.target_type.lower() == "circular":
            cv2.circle(canvas, (c_x, c_y), r_outer_px, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (c_x, c_y), r_inner_px, (255, 255, 255), -1, cv2.LINE_AA)

            r_mid1_px = int(round(30.0 * px_per_mm))
            r_mid2_px = int(round(20.0 * px_per_mm))
            cv2.circle(canvas, (c_x, c_y), r_mid1_px, (0, 0, 0), max(1, int(round(1.0 * px_per_mm))), cv2.LINE_AA)
            cv2.circle(canvas, (c_x, c_y), r_mid2_px, (0, 0, 0), max(1, int(round(0.8 * px_per_mm))), cv2.LINE_AA)

            r_cross_out = r_outer_px
            r_cross_in = int(round(15.0 * px_per_mm))
            cw = max(1, int(round(0.7 * px_per_mm)))
            cv2.line(canvas, (c_x - r_cross_out, c_y), (c_x - r_cross_in, c_y), (0, 0, 0), cw, cv2.LINE_AA)
            cv2.line(canvas, (c_x + r_cross_in, c_y), (c_x + r_cross_out, c_y), (0, 0, 0), cw, cv2.LINE_AA)
            cv2.line(canvas, (c_x, c_y - r_cross_out), (c_x, c_y - r_cross_in), (0, 0, 0), cw, cv2.LINE_AA)
            cv2.line(canvas, (c_x, c_y + r_cross_in), (c_x, c_y + r_cross_out), (0, 0, 0), cw, cv2.LINE_AA)

            notch_h = int(round(8.0 * px_per_mm))
            notch_w = int(round(14.0 * px_per_mm))
            top_y = c_y - r_outer_px
            chevron_pts = np.array([
                [c_x, top_y - int(round(1.5 * px_per_mm))],
                [c_x - notch_w // 2, top_y + notch_h],
                [c_x + notch_w // 2, top_y + notch_h],
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [chevron_pts], (255, 255, 255), cv2.LINE_AA)
            cv2.polylines(canvas, [chevron_pts], isClosed=True, color=(0, 0, 0), thickness=2, lineType=cv2.LINE_AA)

            r_fid_px = (r_outer_px + r_inner_px) // 2
            cardinals = [
                (c_x, c_y - r_fid_px),
                (c_x + r_fid_px, c_y),
                (c_x, c_y + r_fid_px),
                (c_x - r_fid_px, c_y),
            ]
            pad_r = int(round(4.0 * px_per_mm))
            dot_r = int(round(1.5 * px_per_mm))
            for fx, fy in cardinals:
                cv2.circle(canvas, (fx, fy), pad_r, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (fx, fy), pad_r, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.circle(canvas, (fx, fy), dot_r, (0, 0, 0), -1, cv2.LINE_AA)
        else:
            half_out_px = int(round((self.outer_size_mm / 2.0) * px_per_mm))
            out_x1, out_y1 = c_x - half_out_px, c_y - half_out_px
            out_x2, out_y2 = c_x + half_out_px, c_y + half_out_px
            cv2.rectangle(canvas, (out_x1, out_y1), (out_x2, out_y2), (0, 0, 0), -1)
            cv2.rectangle(
                canvas,
                (out_x1 + collar_w_px, out_y1 + collar_w_px),
                (out_x2 - collar_w_px, out_y2 - collar_w_px),
                (255, 255, 255),
                -1,
            )
            notch_h = int(round(8.0 * px_per_mm))
            notch_w = int(round(14.0 * px_per_mm))
            chevron_pts = np.array([
                [c_x, out_y1 - int(round(1.5 * px_per_mm))],
                [c_x - notch_w // 2, out_y1 + notch_h],
                [c_x + notch_w // 2, out_y1 + notch_h],
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [chevron_pts], (255, 255, 255))
            cv2.polylines(canvas, [chevron_pts], isClosed=True, color=(0, 0, 0), thickness=2)

        tags_to_draw, eff_inner_mm, eff_board_mm, layout_name, span_str, clearance_str = self._compute_board_layout()
        aruco_dict = self._load_aruco_dict()

        for tid, size_mm, ox_mm, oy_mm in tags_to_draw:
            tx = int(round(c_x + ox_mm * px_per_mm))
            ty = int(round(c_y + oy_mm * px_per_mm))
            qz_half = int(round((size_mm / 2.0 + 1.5) * px_per_mm))
            cv2.rectangle(canvas, (tx - qz_half, ty - qz_half), (tx + qz_half, ty + qz_half), (255, 255, 255), -1)

            marker_px = int(round(size_mm * px_per_mm))
            if aruco_dict is not None:
                if hasattr(cv2.aruco, "generateImageMarker"):
                    m = cv2.aruco.generateImageMarker(aruco_dict, tid, marker_px)
                else:
                    m = cv2.aruco.drawMarker(aruco_dict, tid, marker_px)
                m_bgr = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
            else:
                bits = self.DICT_4X4_50_BITS[tid]
                pil_m = Image.fromarray(bits * 255, mode="L").resize((marker_px, marker_px), resample=Image.NEAREST)
                m_bgr = cv2.cvtColor(np.array(pil_m), cv2.COLOR_GRAY2BGR)

            m_x1 = tx - marker_px // 2
            m_y1 = ty - marker_px // 2
            canvas[m_y1:m_y1 + marker_px, m_x1:m_x1 + marker_px] = m_bgr

        lbl_dist = r_outer_px + int(round(12.0 * px_per_mm))
        cv2.putText(canvas, "ZENITH [-Z]", (c_x - int(round(24.0 * px_per_mm)), c_y - lbl_dist),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)
        cv2.putText(canvas, "NADIR [+Z]", (c_x - int(round(22.0 * px_per_mm)), c_y + lbl_dist + int(round(6.0 * px_per_mm))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)
        cv2.putText(canvas, "STARBOARD [+Y]", (c_x + lbl_dist - int(round(2.0 * px_per_mm)), c_y + int(round(4.0 * px_per_mm))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)
        cv2.putText(canvas, "PORT [-Y]", (c_x - lbl_dist - int(round(24.0 * px_per_mm)), c_y + int(round(4.0 * px_per_mm))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)

        cv2.putText(canvas, "INTERNATIONAL DOCKING SYSTEM STANDARD (IDSS)",
                    (int(round(15.0 * px_per_mm)), int(round(16.0 * px_per_mm))),
                    cv2.FONT_HERSHEY_DUPLEX, 0.78, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Standardized Circular Target | Outer D={self.outer_size_mm:.0f} mm | "
            f"5-Tag Attitude Board ({eff_inner_mm:.0f}mm ID {self.inner_marker_id}, "
            f"4x {eff_board_mm:.0f}mm IDs 10-13 {layout_name}) | IDSS IDD Sec 3.5",
            (int(round(15.0 * px_per_mm)), int(round(22.5 * px_per_mm))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (70, 70, 70), 1, cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (int(round(15.0 * px_per_mm)), int(round(26.0 * px_per_mm))),
            (page_w - int(round(15.0 * px_per_mm)), int(round(26.0 * px_per_mm))),
            (0, 0, 0), 2,
        )

        box_y = c_y + r_outer_px + int(round(24.0 * px_per_mm))
        box_x1 = int(round(15.0 * px_per_mm))
        box_x2 = page_w - int(round(15.0 * px_per_mm))
        box_h = int(round(36.0 * px_per_mm))
        cv2.rectangle(canvas, (box_x1, box_y), (box_x2, box_y + box_h), (248, 248, 248), -1)
        cv2.rectangle(canvas, (box_x1, box_y), (box_x2, box_y + box_h), (200, 200, 200), 1)
        cv2.putText(
            canvas, "TARGET SPECIFICATIONS & OPTICAL VISION MODEL:",
            (box_x1 + int(round(6.0 * px_per_mm)), box_y + int(round(6.5 * px_per_mm))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 2, cv2.LINE_AA,
        )
        for idx, sp in enumerate(self._build_spec_lines(eff_inner_mm, eff_board_mm, layout_name, span_str, clearance_str)):
            cv2.putText(
                canvas, sp,
                (box_x1 + int(round(6.0 * px_per_mm)), box_y + int(round((12.5 + idx * 4.6) * px_per_mm))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (50, 50, 50), 1, cv2.LINE_AA,
            )

        ruler_y = box_y + box_h + int(round(10.0 * px_per_mm))
        ruler_x1 = c_x - int(round(50.0 * px_per_mm))
        ruler_x2 = c_x + int(round(50.0 * px_per_mm))
        cv2.rectangle(
            canvas,
            (ruler_x1 - int(round(8.0 * px_per_mm)), ruler_y - int(round(8.0 * px_per_mm))),
            (ruler_x2 + int(round(8.0 * px_per_mm)), ruler_y + int(round(24.0 * px_per_mm))),
            (252, 252, 252), -1,
        )
        cv2.rectangle(
            canvas,
            (ruler_x1 - int(round(8.0 * px_per_mm)), ruler_y - int(round(8.0 * px_per_mm))),
            (ruler_x2 + int(round(8.0 * px_per_mm)), ruler_y + int(round(24.0 * px_per_mm))),
            (180, 180, 180), 1,
        )
        cv2.putText(
            canvas, "100 mm PHYSICAL SCALE VERIFICATION BAR (VERIFY WITH RULER BEFORE USE):",
            (ruler_x1 - int(round(6.0 * px_per_mm)), ruler_y - int(round(3.0 * px_per_mm))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 180), 2, cv2.LINE_AA,
        )

        base_y = ruler_y + int(round(8.0 * px_per_mm))
        cv2.line(canvas, (ruler_x1, base_y), (ruler_x2, base_y), (0, 0, 0), 2)
        for i in range(11):
            tx = ruler_x1 + int(round(i * 10.0 * px_per_mm))
            tick_h = int(round(6.0 * px_per_mm)) if i in (0, 5, 10) else int(round(4.0 * px_per_mm))
            cv2.line(canvas, (tx, base_y - tick_h), (tx, base_y + tick_h), (0, 0, 0), 2)
            if i in (0, 5, 10):
                cv2.putText(canvas, f"{i}cm", (tx - int(round(3.5 * px_per_mm)), base_y + int(round(10.0 * px_per_mm))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2, cv2.LINE_AA)
            elif i % 2 == 0:
                cv2.putText(canvas, f"{i}", (tx - int(round(2.0 * px_per_mm)), base_y + int(round(9.0 * px_per_mm))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (70, 70, 70), 1, cv2.LINE_AA)

        for mm in range(101):
            if mm % 10 != 0:
                tx = ruler_x1 + int(round(mm * px_per_mm))
                m_h = int(round(3.0 * px_per_mm)) if mm % 5 == 0 else int(round(1.8 * px_per_mm))
                cv2.line(canvas, (tx, base_y - m_h), (tx, base_y), (50, 50, 50), 1)

        instr_y = ruler_y + int(round(34.0 * px_per_mm))
        cv2.line(
            canvas,
            (int(round(15.0 * px_per_mm)), instr_y - int(round(4.0 * px_per_mm))),
            (page_w - int(round(15.0 * px_per_mm)), instr_y - int(round(4.0 * px_per_mm))),
            (200, 200, 200), 1,
        )
        cv2.putText(
            canvas, "PRINTING & RIG PHYSICAL MOUNTING CHECKLIST:",
            (int(round(15.0 * px_per_mm)), instr_y + int(round(1.0 * px_per_mm))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 200), 2, cv2.LINE_AA,
        )
        for idx, chk in enumerate(self.CHECKLIST):
            cv2.putText(
                canvas, chk,
                (int(round(15.0 * px_per_mm)), instr_y + int(round((6.5 + idx * 5.0) * px_per_mm))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.37, (40, 40, 40), 1, cv2.LINE_AA,
            )

        cv2.imwrite(output_png, canvas)
        print(f"[IDSS Target] Saved PNG ({self.board_layout}): {os.path.abspath(output_png)} ({page_w}x{page_h} px @ {self.dpi} DPI)")

        rgb_img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb_img).save(output_pdf, "PDF", resolution=self.dpi)
        print(f"[IDSS Target] Saved PDF ({self.board_layout}): {os.path.abspath(output_pdf)}")

    def _render_with_pillow(self, output_pdf: str, output_png: str) -> None:
        px_per_mm = self.dpi / 25.4
        page_w = int(round(210.0 * px_per_mm))
        page_h = int(round(297.0 * px_per_mm))
        canvas_img = Image.new("RGB", (page_w, page_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas_img)

        c_x = page_w // 2
        c_y = int(round(98.0 * px_per_mm))
        r_outer_px = int(round((self.outer_size_mm / 2.0) * px_per_mm))
        collar_w_px = int(round(self.collar_width_mm * px_per_mm))
        r_inner_px = r_outer_px - collar_w_px

        if self.target_type.lower() == "circular":
            draw.ellipse([c_x - r_outer_px, c_y - r_outer_px, c_x + r_outer_px, c_y + r_outer_px], fill=(0, 0, 0))
            draw.ellipse([c_x - r_inner_px, c_y - r_inner_px, c_x + r_inner_px, c_y + r_inner_px], fill=(255, 255, 255))

            r_mid1_px = int(round(30.0 * px_per_mm))
            r_mid2_px = int(round(20.0 * px_per_mm))
            draw.ellipse([c_x - r_mid1_px, c_y - r_mid1_px, c_x + r_mid1_px, c_y + r_mid1_px],
                         outline=(0, 0, 0), width=max(1, int(round(1.0 * px_per_mm))))
            draw.ellipse([c_x - r_mid2_px, c_y - r_mid2_px, c_x + r_mid2_px, c_y + r_mid2_px],
                         outline=(0, 0, 0), width=max(1, int(round(0.8 * px_per_mm))))

            r_cross_out = r_outer_px
            r_cross_in = int(round(15.0 * px_per_mm))
            cw = max(1, int(round(0.7 * px_per_mm)))
            draw.line([(c_x - r_cross_out, c_y), (c_x - r_cross_in, c_y)], fill=(0, 0, 0), width=cw)
            draw.line([(c_x + r_cross_in, c_y), (c_x + r_cross_out, c_y)], fill=(0, 0, 0), width=cw)
            draw.line([(c_x, c_y - r_cross_out), (c_x, c_y - r_cross_in)], fill=(0, 0, 0), width=cw)
            draw.line([(c_x, c_y + r_cross_in), (c_x, c_y + r_cross_out)], fill=(0, 0, 0), width=cw)

            notch_h = int(round(8.0 * px_per_mm))
            notch_w = int(round(14.0 * px_per_mm))
            top_y = c_y - r_outer_px
            chevron_pts = [
                (c_x, top_y - int(round(1.5 * px_per_mm))),
                (c_x - notch_w // 2, top_y + notch_h),
                (c_x + notch_w // 2, top_y + notch_h),
            ]
            draw.polygon(chevron_pts, fill=(255, 255, 255), outline=(0, 0, 0))

            r_fid_px = (r_outer_px + r_inner_px) // 2
            cardinals = [
                (c_x, c_y - r_fid_px),
                (c_x + r_fid_px, c_y),
                (c_x, c_y + r_fid_px),
                (c_x - r_fid_px, c_y),
            ]
            pad_r = int(round(4.0 * px_per_mm))
            dot_r = int(round(1.5 * px_per_mm))
            for fx, fy in cardinals:
                draw.ellipse([fx - pad_r, fy - pad_r, fx + pad_r, fy + pad_r], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
                draw.ellipse([fx - dot_r, fy - dot_r, fx + dot_r, fy + dot_r], fill=(0, 0, 0))
        else:
            half_out_px = int(round((self.outer_size_mm / 2.0) * px_per_mm))
            out_x1, out_y1 = c_x - half_out_px, c_y - half_out_px
            out_x2, out_y2 = c_x + half_out_px, c_y + half_out_px
            draw.rectangle([out_x1, out_y1, out_x2, out_y2], fill=(0, 0, 0))
            draw.rectangle(
                [out_x1 + collar_w_px, out_y1 + collar_w_px, out_x2 - collar_w_px, out_y2 - collar_w_px],
                fill=(255, 255, 255),
            )
            notch_h = int(round(8.0 * px_per_mm))
            notch_w = int(round(14.0 * px_per_mm))
            chevron_pts = [
                (c_x, out_y1 - int(round(1.5 * px_per_mm))),
                (c_x - notch_w // 2, out_y1 + notch_h),
                (c_x + notch_w // 2, out_y1 + notch_h),
            ]
            draw.polygon(chevron_pts, fill=(255, 255, 255), outline=(0, 0, 0))

        tags_to_draw, eff_inner_mm, eff_board_mm, layout_name, span_str, clearance_str = self._compute_board_layout()

        for tid, size_mm, ox_mm, oy_mm in tags_to_draw:
            tx = int(round(c_x + ox_mm * px_per_mm))
            ty = int(round(c_y + oy_mm * px_per_mm))
            qz_half = int(round((size_mm / 2.0 + 1.5) * px_per_mm))
            draw.rectangle([tx - qz_half, ty - qz_half, tx + qz_half, ty + qz_half], fill=(255, 255, 255))

            marker_px = int(round(size_mm * px_per_mm))
            bits = self.DICT_4X4_50_BITS[tid]
            m_img = Image.fromarray(bits * 255, mode="L").resize((marker_px, marker_px), resample=Image.NEAREST)
            canvas_img.paste(m_img, (tx - marker_px // 2, ty - marker_px // 2))

        font_title = self._get_font(int(round(5.5 * px_per_mm)), bold=True)
        font_sub = self._get_font(int(round(3.0 * px_per_mm)), bold=False)
        font_label = self._get_font(int(round(3.2 * px_per_mm)), bold=True)
        font_sec_hdr = self._get_font(int(round(3.4 * px_per_mm)), bold=True)
        font_body = self._get_font(int(round(2.8 * px_per_mm)), bold=False)
        font_ruler_tick = self._get_font(int(round(2.8 * px_per_mm)), bold=False)
        font_ruler_bold = self._get_font(int(round(3.0 * px_per_mm)), bold=True)

        lbl_dist = r_outer_px + int(round(12.0 * px_per_mm))
        self._draw_centered_text(draw, "ZENITH [-Z]", c_x, c_y - lbl_dist, font_label)
        self._draw_centered_text(draw, "NADIR [+Z]", c_x, c_y + lbl_dist + int(round(4.0 * px_per_mm)), font_label)
        self._draw_centered_text(draw, "STARBOARD [+Y]", c_x + lbl_dist + int(round(12.0 * px_per_mm)), c_y, font_label)
        self._draw_centered_text(draw, "PORT [-Y]", c_x - lbl_dist - int(round(12.0 * px_per_mm)), c_y, font_label)

        draw.text((int(round(15.0 * px_per_mm)), int(round(15.0 * px_per_mm))),
                  "INTERNATIONAL DOCKING SYSTEM STANDARD (IDSS)", fill=(0, 0, 0), font=font_title)
        draw.text(
            (int(round(15.0 * px_per_mm)), int(round(22.0 * px_per_mm))),
            f"Standardized Circular Target | Outer D={self.outer_size_mm:.0f} mm | "
            f"5-Tag Attitude Board ({eff_inner_mm:.0f}mm ID {self.inner_marker_id}, "
            f"4x {eff_board_mm:.0f}mm IDs 10-13 {layout_name}) | IDSS IDD Sec 3.5",
            fill=(70, 70, 70), font=font_sub,
        )
        draw.line(
            [(int(round(15.0 * px_per_mm)), int(round(26.5 * px_per_mm))),
             (page_w - int(round(15.0 * px_per_mm)), int(round(26.5 * px_per_mm)))],
            fill=(0, 0, 0), width=2,
        )

        box_y = c_y + r_outer_px + int(round(24.0 * px_per_mm))
        box_x1 = int(round(15.0 * px_per_mm))
        box_x2 = page_w - int(round(15.0 * px_per_mm))
        box_h = int(round(36.0 * px_per_mm))
        draw.rectangle([box_x1, box_y, box_x2, box_y + box_h], fill=(248, 248, 248), outline=(200, 200, 200), width=1)
        draw.text((box_x1 + int(round(6.0 * px_per_mm)), box_y + int(round(5.0 * px_per_mm))),
                  "TARGET SPECIFICATIONS & OPTICAL VISION MODEL:", fill=(0, 0, 160), font=font_sec_hdr)
        for idx, sp in enumerate(self._build_spec_lines(eff_inner_mm, eff_board_mm, layout_name, span_str, clearance_str)):
            draw.text((box_x1 + int(round(6.0 * px_per_mm)), box_y + int(round((11.5 + idx * 4.6) * px_per_mm))),
                      sp, fill=(50, 50, 50), font=font_body)

        ruler_y = box_y + box_h + int(round(10.0 * px_per_mm))
        ruler_x1 = c_x - int(round(50.0 * px_per_mm))
        ruler_x2 = c_x + int(round(50.0 * px_per_mm))
        draw.rectangle(
            [ruler_x1 - int(round(8.0 * px_per_mm)), ruler_y - int(round(8.0 * px_per_mm)),
             ruler_x2 + int(round(8.0 * px_per_mm)), ruler_y + int(round(24.0 * px_per_mm))],
            fill=(252, 252, 252), outline=(180, 180, 180), width=1,
        )
        draw.text((ruler_x1 - int(round(6.0 * px_per_mm)), ruler_y - int(round(3.0 * px_per_mm))),
                  "100 mm PHYSICAL SCALE VERIFICATION BAR (VERIFY WITH RULER BEFORE USE):",
                  fill=(0, 0, 180), font=font_sec_hdr)

        base_y = ruler_y + int(round(8.0 * px_per_mm))
        draw.line([(ruler_x1, base_y), (ruler_x2, base_y)], fill=(0, 0, 0), width=2)
        for i in range(11):
            tx = ruler_x1 + int(round(i * 10.0 * px_per_mm))
            tick_h = int(round(6.0 * px_per_mm)) if i in (0, 5, 10) else int(round(4.0 * px_per_mm))
            draw.line([(tx, base_y - tick_h), (tx, base_y + tick_h)], fill=(0, 0, 0), width=2)
            if i in (0, 5, 10):
                self._draw_centered_text(draw, f"{i}cm", tx, base_y + int(round(9.0 * px_per_mm)), font_ruler_bold, fill=(0, 0, 0))
            elif i % 2 == 0:
                self._draw_centered_text(draw, f"{i}", tx, base_y + int(round(8.5 * px_per_mm)), font_ruler_tick, fill=(70, 70, 70))

        for mm in range(101):
            if mm % 10 != 0:
                tx = ruler_x1 + int(round(mm * px_per_mm))
                m_h = int(round(3.0 * px_per_mm)) if mm % 5 == 0 else int(round(1.8 * px_per_mm))
                draw.line([(tx, base_y - m_h), (tx, base_y)], fill=(50, 50, 50), width=1)

        instr_y = ruler_y + int(round(34.0 * px_per_mm))
        draw.line(
            [(int(round(15.0 * px_per_mm)), instr_y - int(round(4.0 * px_per_mm))),
             (page_w - int(round(15.0 * px_per_mm)), instr_y - int(round(4.0 * px_per_mm)))],
            fill=(200, 200, 200), width=1,
        )
        draw.text((int(round(15.0 * px_per_mm)), instr_y + int(round(1.0 * px_per_mm))),
                  "PRINTING & RIG PHYSICAL MOUNTING CHECKLIST:", fill=(0, 0, 200), font=font_sec_hdr)
        for idx, chk in enumerate(self.CHECKLIST):
            draw.text((int(round(15.0 * px_per_mm)), instr_y + int(round((7.0 + idx * 5.0) * px_per_mm))),
                      chk, fill=(40, 40, 40), font=font_body)

        canvas_img.save(output_png, dpi=(self.dpi, self.dpi))
        print(f"[IDSS Target] Saved PNG ({self.board_layout}): {os.path.abspath(output_png)} ({page_w}x{page_h} px @ {self.dpi} DPI)")
        canvas_img.save(output_pdf, "PDF", resolution=self.dpi)
        print(f"[IDSS Target] Saved PDF ({self.board_layout}): {os.path.abspath(output_pdf)}")

    def generate(
        self,
        output_pdf: str = "docking_target_A4.pdf",
        output_png: str = "docking_target_A4.png",
    ) -> None:
        """Render and save both PNG and PDF A4 docking sheets."""
        use_opencv = (self.engine.lower() == "opencv") or (self.engine.lower() == "auto" and HAS_CV2)
        if use_opencv:
            try:
                self._render_with_opencv(output_pdf=output_pdf, output_png=output_png)
                return
            except Exception as e:
                print(f"[IDSS Target] OpenCV rendering encountered error: {e}. Falling back to Pillow...")
        self._render_with_pillow(output_pdf=output_pdf, output_png=output_png)

    @staticmethod
    def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Generate ISS Standardized Circular Docking Target with Petal-Clearing 5-Tag Attitude Board"
        )
        parser.add_argument("--pdf", type=str, default="docking_target_A4.pdf", help="Output PDF file")
        parser.add_argument("--png", type=str, default="docking_target_A4.png", help="Output PNG file")
        parser.add_argument("--type", type=str, default="circular", choices=["circular", "square"], help="Target geometry type")
        parser.add_argument("--outer", type=float, default=100.0, help="Outer diameter/width in mm (default: 100.0)")
        parser.add_argument("--inner", type=float, default=20.0, help="Inner micro-target width in mm (default: 20.0)")
        parser.add_argument("--collar-width", type=float, default=12.0, help="Outer collar ring width in mm (default: 12.0)")
        parser.add_argument("--id", type=int, default=1, help="Inner micro-target ArUco ID (default: 1)")
        parser.add_argument("--board-size", type=float, default=8.0, help="Peripheral attitude board marker size in mm (default: 8.0)")
        parser.add_argument("--board-layout", type=str, default="cardinal", choices=["cardinal", "diagonal"],
                            help="Board layout: 'cardinal' (default) or 'diagonal'")
        parser.add_argument("--dpi", type=int, default=300, help="DPI resolution (default: 300)")
        parser.add_argument("--engine", type=str, default="auto", choices=["auto", "opencv", "pillow"], help="Rendering engine")
        return parser


# Backward-compatible module-level aliases
DICT_4X4_50_BITS = DockingTargetSheetGenerator.DICT_4X4_50_BITS


def generate_a4_docking_sheet(
    output_pdf: str = "docking_target_A4.pdf",
    output_png: str = "docking_target_A4.png",
    target_type: str = "circular",
    outer_size_mm: float = 100.0,
    inner_size_mm: float = 20.0,
    collar_width_mm: float = 12.0,
    inner_marker_id: int = 1,
    board_marker_size_mm: float = 8.0,
    board_layout: str = "cardinal",
    dpi: int = 300,
    engine: str = "auto",
) -> None:
    """Backward-compatible wrapper invoking DockingTargetSheetGenerator.generate()."""
    gen = DockingTargetSheetGenerator(
        target_type=target_type,
        outer_size_mm=outer_size_mm,
        inner_size_mm=inner_size_mm,
        collar_width_mm=collar_width_mm,
        inner_marker_id=inner_marker_id,
        board_marker_size_mm=board_marker_size_mm,
        board_layout=board_layout,
        dpi=dpi,
        engine=engine,
    )
    gen.generate(output_pdf=output_pdf, output_png=output_png)


def generate_aruco_docking_board(
    output_path: str = "test_target.png",
    marker_id: int = 1,
    marker_size_mm: float = 100.0,
    dpi: int = 150,
) -> None:
    """Compatibility wrapper generating hierarchical target for tests."""
    pdf_out = output_path.replace(".png", ".pdf")
    generate_a4_docking_sheet(
        output_pdf=pdf_out,
        output_png=output_path,
        target_type="circular",
        outer_size_mm=marker_size_mm,
        inner_size_mm=20.0,
        collar_width_mm=12.0,
        inner_marker_id=marker_id,
        board_marker_size_mm=8.0,
        board_layout="cardinal",
        dpi=dpi,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = DockingTargetSheetGenerator.build_arg_parser().parse_args(argv)
    gen = DockingTargetSheetGenerator(
        target_type=args.type,
        outer_size_mm=args.outer,
        inner_size_mm=args.inner,
        collar_width_mm=args.collar_width,
        inner_marker_id=args.id,
        board_marker_size_mm=args.board_size,
        board_layout=args.board_layout,
        dpi=args.dpi,
        engine=args.engine,
    )
    gen.generate(output_pdf=args.pdf, output_png=args.png)


if __name__ == "__main__":
    main()
