"""
postprocess.py
---------------
Stage 6 of the pipeline: Post-processing and Format Validation.
Cleans up common OCR misreads and checks whether the recognized text
resembles a plausible plate string.
"""
import re

# common OCR confusions on plate-style fonts
_CORRECTIONS = {
    "O": "0",  # only applied to segments that should be numeric, handled by caller if needed
}

_PLATE_PATTERN = re.compile(r"^[A-Z0-9 ]{4,15}$")


def clean_text(text):
    text = text.upper()
    text = re.sub(r"[^A-Z0-9 ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_plausible_plate(text):
    return bool(_PLATE_PATTERN.match(text)) and any(ch.isdigit() for ch in text)
