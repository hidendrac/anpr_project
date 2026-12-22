"""
plate_detector.py
------------------
Stage 3 of the pipeline: Number Plate Localization.
Finds contours in the edge map and filters them by aspect ratio / area to
identify the most likely number-plate region, then crops it.
"""
import cv2


def find_plate_contour(edges, image_area, gray=None, min_area_ratio=0.003, max_area_ratio=0.12,
                        min_aspect=2.2, max_aspect=5.5, lower_region_ratio=0.35):
    """
    Search contours for a rectangular region whose size, aspect ratio,
    vertical position and brightness match a typical number plate.

    A number plate is typically: rectangular, wider than tall (aspect
    ~2.5-5), located in the lower portion of the vehicle image, and
    brighter than its surroundings (light background with dark text).

    Returns the bounding box (x, y, w, h) of the best candidate, or None.
    """
    H = edges.shape[0]
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:40]

    best_box = None
    best_score = -1

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        area_ratio = area / image_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        aspect = w / float(h)
        if aspect < min_aspect or aspect > max_aspect:
            continue
        # plates sit in the lower portion of a rear-view vehicle image
        if (y + h) < H * lower_region_ratio:
            continue

        # approximate the contour to check for a roughly rectangular shape
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        rectangularity = 1.0 if len(approx) in (4, 5, 6) else 0.5

        # brightness bonus: plates are usually light-coloured
        brightness_score = 1.0
        if gray is not None:
            roi = gray[y:y + h, x:x + w]
            if roi.size > 0:
                brightness_score = float(roi.mean()) / 255.0

        score = rectangularity * (0.4 + 0.6 * brightness_score)
        if score > best_score:
            best_score = score
            best_box = (x, y, w, h)

    return best_box


def crop_plate(image, box, pad=6):
    x, y, w, h = box
    H, W = image.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    return image[y0:y1, x0:x1]
