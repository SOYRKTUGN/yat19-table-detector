"""Geometry and rendering of four-point table boundaries."""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from .storage import validate_corners


def table_record(score, corners, size):
    """Clip a polygon to pixel coordinates and reject degenerate shapes."""
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all() or not np.isfinite(score):
        return None
    clipped = np.clip(points, [0, 0], [size[0] - 1, size[1] - 1])
    try:
        validate_corners(clipped)
    except ValueError:
        return None
    return {"score": float(score), "corners": clipped.tolist()}


def box_corners(box):
    x_min, y_min, x_max, y_max = box
    return [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]


def _edge_segments(region):
    blurred = cv2.GaussianBlur(np.asarray(region), (3, 3), 0)
    return cv2.HoughLinesP(
        cv2.Canny(blurred, 50, 150), 1, np.pi / 360,
        threshold=max(20, region.width // 6),
        minLineLength=int(0.55 * region.width),
        maxLineGap=max(2, region.width // 12),
    )


def _consistent_tilt(segments, height):
    if segments is None:
        return None
    x_start, y_start, x_end, y_end = segments.reshape(-1, 4).T
    dx = x_end - x_start
    angles = np.rad2deg(np.arctan2((y_end - y_start) * np.sign(dx), np.abs(dx)))
    midpoint = (y_start + y_end) / 2
    horizontal = np.abs(angles) <= 8
    groups = [
        angles[horizontal & (midpoint <= height / 3)],
        angles[horizontal & (midpoint >= 2 * height / 3)],
    ]
    if any(not len(group) for group in groups):
        return None
    top_angle, bottom_angle = (np.median(group) for group in groups)
    tilt = (top_angle + bottom_angle) / 2
    if abs(top_angle - bottom_angle) > 0.75 or abs(tilt) < 0.75:
        return None
    return tilt


def _rotated_corners(rectangle, angle):
    radians = np.deg2rad(angle)
    cosine, sine = np.cos(radians), np.sin(radians)
    size = rectangle[2] - rectangle[0]
    system = [[cosine, abs(sine)], [abs(sine), cosine]]
    half_width, half_height = np.linalg.solve(system, size) / 2
    if half_width <= 0 or half_height <= 0:
        return None
    local = np.asarray(box_corners((-half_width, -half_height, half_width, half_height)))
    rotation = np.array([[cosine, sine], [-sine, cosine]])
    return local @ rotation + (rectangle[0] + rectangle[2]) / 2


def refine_with_lines(table, image):
    """Use consistent upper/lower lines to adjust the axis-aligned rectangle."""
    rectangle = np.asarray(table["corners"])
    left, top = rectangle[0]
    right, bottom = rectangle[2]
    region = image.crop((int(left), int(top), int(np.ceil(right)), int(np.ceil(bottom)))).convert("L")
    region.thumbnail((640, 640), Image.Resampling.LANCZOS)
    if min(region.size) < 32:
        return table
    tilt = _consistent_tilt(_edge_segments(region), region.height)
    if tilt is None:
        return table
    corners = _rotated_corners(rectangle, tilt)
    if corners is None:
        return table
    return table_record(table["score"], corners, image.size) or table


def draw_tables(image, tables, color):
    pen = ImageDraw.Draw(image)
    width = max(2, min(image.size) // 300)
    for table in tables:
        boundary = list(map(tuple, table["corners"]))
        pen.line([*boundary, boundary[0]], fill=color, width=width)
        if "score" in table:
            pen.text(boundary[0], f'{table["score"]:.2f}', fill=color, stroke_width=1)
