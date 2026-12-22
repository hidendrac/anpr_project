# Vehicle Number Plate Detection System Based on OCR

An end-to-end pipeline that detects a vehicle's number plate in an image
and recognizes the plate text using Optical Character Recognition (OCR).

## Pipeline Stages

1. **Image Acquisition** — load a vehicle image from disk (or camera feed).
2. **Pre-processing** — grayscale conversion, noise removal (bilateral
   filter), and edge detection (Canny).
3. **Plate Localization** — contour detection filtered by aspect ratio,
   area, vertical position and brightness to find the plate region.
4. **Character Segmentation** — contour-based segmentation of individual
   characters on the cropped plate (used for visualization).
5. **OCR Recognition** — Tesseract OCR reads the plate text from the
   cleaned-up, upscaled plate crop.
6. **Post-processing** — cleans the OCR output and validates it against a
   plausible plate-format pattern.

## Project Structure

```
anpr_project/
├── main.py                 # runs the full pipeline
├── generate_sample.py       # creates synthetic test images (no camera needed)
├── requirements.txt
├── src/
│   ├── preprocess.py        # Stage 2
│   ├── plate_detector.py    # Stage 3
│   ├── segmentation.py      # Stage 4
│   ├── ocr_reader.py        # Stage 5
│   └── postprocess.py       # Stage 6
├── sample_images/           # test vehicle images
└── output/                  # annotated results (created on run)
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Install the Tesseract OCR engine separately (it is not a Python package):

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt install tesseract-ocr
```

## Usage

Generate sample test images (synthetic vehicle images with a printed
plate — substitute your own photos for real testing):

```bash
python3 generate_sample.py
```

Run the pipeline on a single image:

```bash
python3 main.py --image sample_images/vehicle_1.jpg
```

Run on every image in `sample_images/`:

```bash
python3 main.py --all
```

Results (annotated image, cropped plate, segmented characters, edge map)
are written to `output/`. A summary is printed to the console, e.g.:

```
[vehicle_1] Detected plate -> 'BA24PA5678'  (valid format: True)
--- Summary ---
Images processed : 3
Plates detected  : 3
Valid format     : 3
```

## Notes for Real-World Deployment

- Replace `sample_images/` with real vehicle photographs or a camera /
  CCTV feed for production use.
- Detection thresholds in `plate_detector.py` (area ratio, aspect ratio,
  brightness weighting) may need re-tuning for your camera angle,
  distance, and regional plate design.
- For challenging conditions (low light, motion blur, angled plates), a
  deep-learning-based detector (e.g., a fine-tuned YOLO model) will
  outperform the classical contour-based approach used here.
