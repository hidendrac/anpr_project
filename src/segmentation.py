"""
segmentation.py
----------------
Stage 4 of the pipeline: Character Segmentation.
Thresholds the cropped plate and finds bounding boxes of individual
characters, ordered left to right. Used mainly for visualization; OCR is
run on the whole plate image for better accuracy.
"""
import cv2


def segment_characters(plate_gray, min_height_ratio=0.35, max_width_ratio=0.35):
    """Return a list of (x, y, w, h) character bounding boxes, left to right."""
    _, thresh = cv2.threshold(plate_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    H, W = plate_gray.shape[:2]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < min_height_ratio * H:
            continue
        if w > max_width_ratio * W:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])  # left to right
    return boxes
