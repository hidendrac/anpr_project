"""
preprocess.py
-------------
Stage 2 of the pipeline: Image Pre-processing.
Converts the input image to grayscale, removes noise, and prepares an
edge map used for plate localization.
"""
import cv2


def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(gray_image):
    return cv2.bilateralFilter(gray_image, d=11, sigmaColor=17, sigmaSpace=17)


def edge_map(gray_image):
    return cv2.Canny(gray_image, threshold1=30, threshold2=200)


def preprocess(image):
    """Run the full pre-processing chain and return (gray, denoised, edges)."""
    gray = to_grayscale(image)
    denoised = denoise(gray)
    edges = edge_map(denoised)
    return gray, denoised, edges
