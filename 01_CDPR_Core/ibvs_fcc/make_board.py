"""
make_board.py
Object-oriented generator for the 5-tag attitude board designed to stay 100% clear
of the 3 intermeshing 45-deg guiding petals (petals fold inward from R = 40 mm to
R_tip = 25.86 mm).

Layout Options:
1. Cardinal (default):
   - 1x 20.0 mm inner tag (ID 1) at (0, 0) mm
   - 4x 8.0 mm outer tags (IDs 10-13) on cardinal axes at 16.0 mm (Zenith, Starboard, Nadir, Port)
   - Max corner radius = 20.40 mm (clearance to petal tips = 5.46 mm)
2. Diagonal:
   - 1x 14.0 mm inner tag (ID 1) at (0, 0) mm
   - 4x 8.0 mm outer tags (IDs 10-13) at (+/-12.0, +/-12.0) mm
   - Max corner radius = 22.63 mm (clearance to petal tips = 3.23 mm)

Saved at 600 DPI as docking_target_board_600dpi.png.
Print at 100% / 'actual size' (total sheet 60 x 60 mm).
"""

from __future__ import annotations

import argparse
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class AttitudeBoardGenerator:
    """Generates print-ready 600 DPI 5-tag coplanar ArUco attitude boards."""

    # Verified exact OpenCV DICT_4X4_50 patterns (4x4 data bits + 1-bit black border -> 6x6 grid)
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

    CARDINAL_LAYOUT: Dict[int, Tuple[float, float]] = {
        10: (0.0, -16.0),   # Zenith [-Z]
        11: (16.0, 0.0),    # Starboard [+Y]
        12: (0.0, 16.0),    # Nadir [+Z]
        13: (-16.0, 0.0),   # Port [-Y]
    }

    DIAGONAL_LAYOUT: Dict[int, Tuple[float, float]] = {
        10: (-12.0, -12.0),
        11: (12.0, -12.0),
        12: (12.0, 12.0),
        13: (-12.0, 12.0),
    }

    def __init__(self, dpi: int = 600, sheet_mm: float = 60.0):
        self.dpi = int(dpi)
        self.sheet_mm = float(sheet_mm)
        self.ppm = self.dpi / 25.4
        self._aruco_dict = self._load_aruco_dict()

    @staticmethod
    def _load_aruco_dict():
        if HAS_CV2 and hasattr(cv2, "aruco"):
            if hasattr(cv2.aruco, "getPredefinedDictionary"):
                return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            if hasattr(cv2.aruco, "Dictionary_get"):
                return cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        return None

    def render_marker(self, marker_id: int, size_mm: float) -> np.ndarray:
        """Render an ArUco marker to a square grayscale uint8 array."""
        n = int(round(size_mm * self.ppm))
        if self._aruco_dict is not None:
            if hasattr(cv2.aruco, "generateImageMarker"):
                return cv2.aruco.generateImageMarker(self._aruco_dict, marker_id, n)
            return cv2.aruco.drawMarker(self._aruco_dict, marker_id, n)
        grid = self.DICT_4X4_50_BITS[marker_id] * 255
        img_m = Image.fromarray(grid, mode="L").resize((n, n), resample=Image.NEAREST)
        return np.array(img_m, dtype=np.uint8)

    def generate(
        self,
        output_path: str = "docking_target_board_600dpi.png",
        layout_mode: str = "cardinal",
    ) -> np.ndarray:
        """Generate and save the 5-tag attitude board PNG at configured DPI."""
        width_px = int(round(self.sheet_mm * self.ppm))
        img = np.full((width_px, width_px), 255, dtype=np.uint8)

        def _place(marker_img: np.ndarray, cx_mm: float, cy_mm: float) -> None:
            n = marker_img.shape[0]
            x0 = int(round(width_px / 2.0 + cx_mm * self.ppm - n / 2.0))
            y0 = int(round(width_px / 2.0 + cy_mm * self.ppm - n / 2.0))
            img[y0:y0 + n, x0:x0 + n] = marker_img

        if layout_mode.lower() == "diagonal":
            _place(self.render_marker(1, 14.0), 0.0, 0.0)
            for tag_id, (pos_x, pos_y) in self.DIAGONAL_LAYOUT.items():
                _place(self.render_marker(tag_id, 8.0), pos_x, pos_y)
        else:
            _place(self.render_marker(1, 20.0), 0.0, 0.0)
            for tag_id, (pos_x, pos_y) in self.CARDINAL_LAYOUT.items():
                _place(self.render_marker(tag_id, 8.0), pos_x, pos_y)

        pil_img = Image.fromarray(img)
        pil_img.save(output_path, dpi=(self.dpi, self.dpi))
        print(
            f"[Board] Successfully saved {self.dpi} DPI target board ({layout_mode}) -> "
            f"{output_path} ({width_px}x{width_px} px, {self.sheet_mm:.0f}x{self.sheet_mm:.0f} mm)"
        )
        return img

    @staticmethod
    def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Generate 600 DPI Attitude Board")
        parser.add_argument("--out", type=str, default="docking_target_board_600dpi.png", help="Output file path")
        parser.add_argument("--layout", type=str, default="cardinal", choices=["cardinal", "diagonal"], help="Board layout mode")
        return parser


# Backward-compatible module-level aliases
DICT_4X4_50_BITS = AttitudeBoardGenerator.DICT_4X4_50_BITS


def generate_board(
    output_path: str = "docking_target_board_600dpi.png",
    layout_mode: str = "cardinal",
) -> np.ndarray:
    """Backward-compatible wrapper invoking AttitudeBoardGenerator.generate()."""
    return AttitudeBoardGenerator().generate(output_path=output_path, layout_mode=layout_mode)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = AttitudeBoardGenerator.build_arg_parser().parse_args(argv)
    AttitudeBoardGenerator().generate(output_path=args.out, layout_mode=args.layout)


if __name__ == "__main__":
    main()
