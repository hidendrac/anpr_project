"""
main.py
-------
Vehicle Number Plate Detection System using OCR — end-to-end pipeline.

Stages:
  1. Image Acquisition      -> load image from disk
  2. Pre-processing         -> grayscale, denoise, edge detection
  3. Plate Localization     -> contour + geometric filtering
  4. Character Segmentation -> per-character bounding boxes (visualization)
  5. OCR Recognition        -> Tesseract OCR on the cropped plate
  6. Post-processing        -> clean & validate recognized text

Usage:
    python3 main.py --image sample_images/vehicle_1.jpg
    python3 main.py --all        # run on every image in sample_images/
"""
import argparse
import os
import sys
import time

import cv2

sys.path.append(os.path.dirname(__file__))
from src.preprocess import preprocess
from src.plate_detector import find_plate_contour, crop_plate
from src.segmentation import segment_characters
from src.ocr_reader import recognize_text
from src.postprocess import clean_text, is_plausible_plate

BASE_DIR = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_image(image_path, save_visuals=True):
    name = os.path.splitext(os.path.basename(image_path))[0]
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return None

    t0 = time.time()

    # Stage 2: Pre-processing
    gray, denoised, edges = preprocess(image)

    # Stage 3: Plate Localization
    box = find_plate_contour(edges, image.shape[0] * image.shape[1], gray=denoised)
    result = {"image": image_path, "plate_text": None, "valid_format": False, "box": box}

    annotated = image.copy()

    if box is None:
        print(f"[{name}] Plate not detected.")
        result["status"] = "not_detected"
    else:
        x, y, w, h = box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)

        plate_img = crop_plate(image, box)
        plate_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

        # Stage 4: Character segmentation (for visualization)
        char_boxes = segment_characters(plate_gray)
        plate_vis = plate_img.copy()
        for (cx, cy, cw, ch) in char_boxes:
            cv2.rectangle(plate_vis, (cx, cy), (cx + cw, cy + ch), (255, 0, 0), 2)

        # Stage 5: OCR recognition
        raw_text = recognize_text(plate_img)

        # Stage 6: Post-processing
        text = clean_text(raw_text)
        valid = is_plausible_plate(text)

        result["plate_text"] = text
        result["valid_format"] = valid
        result["status"] = "detected"

        label = text if text else "(no text read)"
        cv2.putText(annotated, label, (x, max(0, y - 15)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2, cv2.LINE_AA)

        if save_visuals:
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_plate_crop.jpg"), plate_img)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_plate_segmented.jpg"), plate_vis)

        print(f"[{name}] Detected plate -> '{text}'  (valid format: {valid})")

    if save_visuals:
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_annotated.jpg"), annotated)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_edges.jpg"), edges)

    result["time_sec"] = round(time.time() - t0, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description="Vehicle Number Plate Detection using OCR")
    parser.add_argument("--image", type=str, help="Path to a single vehicle image")
    parser.add_argument("--all", action="store_true", help="Run on all images in sample_images/")
    args = parser.parse_args()

    if args.all or not args.image:
        sample_dir = os.path.join(BASE_DIR, "sample_images")
        images = sorted(
            os.path.join(sample_dir, f) for f in os.listdir(sample_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
    else:
        images = [args.image]

    results = [process_image(p) for p in images]

    detected = sum(1 for r in results if r and r["status"] == "detected")
    correct_format = sum(1 for r in results if r and r.get("valid_format"))
    print("\n--- Summary ---")
    print(f"Images processed : {len(results)}")
    print(f"Plates detected  : {detected}")
    print(f"Valid format     : {correct_format}")
    print(f"Outputs saved to : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
