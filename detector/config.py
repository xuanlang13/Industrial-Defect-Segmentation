"""Frozen official-test operating protocol. Do not tune from TEST observations."""
import re
from pathlib import Path

FROZEN_THRESHOLD = 0.20
EXPECTED_SHA256 = 'c0f6257ca30a5dd165a294096c1f64f06a619e87323749a359e66b4d83eed0f5'
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / 'models' / 'r18_rgb_seed456.pt'
TARGET_H, TARGET_W = 640, 256
SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
COPY_SUFFIX = re.compile(r'(?i)(?:\s*\((?:copy|副本)(?:\s*\d+)?\)|\s*-\s*copy)$')
COLUMNS = [
    'source', 'status', 'decision', 'max_probability', 'predicted_pixels_640x256',
    'predicted_pixels_in_content_640x256', 'padding_only_detection',
    'predicted_pixels_original', 'num_contours', 'original_width', 'original_height',
    'inference_ms', 'end_to_end_ms', 'mask_path', 'overlay_path', 'heatmap_path', 'error',
]
