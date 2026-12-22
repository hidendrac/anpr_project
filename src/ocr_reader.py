"""
ocr_reader.py
-------------
Stage 5 of the pipeline: OCR-based Character Recognition.
Passes the cropped, cleaned-up plate image to Tesseract OCR and returns
the recognized text.
"""
import cv2
import pytesseract

# Restrict Tesseract to a whitelist of characters typically found on
# number plates (uppercase letters, digits, spaces).
TESSERACT_CONFIG = (
    "--oem 3 --psm 7 "
    "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
)


def prepare_for_ocr(plate_bgr):
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 9, 20, 20)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def recognize_text(plate_bgr):
    processed = prepare_for_ocr(plate_bgr)
    raw_text = pytesseract.image_to_string(processed, config=TESSERACT_CONFIG)
    return raw_text.strip()
