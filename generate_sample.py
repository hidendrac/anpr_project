"""
generate_sample.py
-------------------
Creates synthetic test images of a vehicle rear-view with a visible number
plate. Used only because a live camera / real vehicle-image dataset is not
available in this environment. In real deployment, replace these with
actual camera captures.
"""
import os
import random
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(os.path.dirname(__file__), "sample_images")
os.makedirs(OUT_DIR, exist_ok=True)

PLATES = ["BA 24 PA 5678", "GA 2 KHA 1234", "LU 5 PA 9081"]


def font(size):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_vehicle_image(plate_text, filename, w=900, h=650):
    img = Image.new("RGB", (w, h), (235, 238, 242))  # background
    draw = ImageDraw.Draw(img)

    # road
    draw.rectangle([0, h - 120, w, h], fill=(120, 120, 120))
    draw.line([0, h - 120, w, h - 120], fill=(200, 200, 200), width=3)

    # vehicle body (simple rear-view silhouette)
    body_color = random.choice([(60, 70, 90), (100, 20, 20), (30, 90, 60), (40, 40, 45)])
    draw.rounded_rectangle([150, 180, w - 150, h - 130], radius=30, fill=body_color)
    draw.rounded_rectangle([180, 120, w - 180, 230], radius=20, fill=body_color)  # roof line

    # rear windshield
    draw.rounded_rectangle([230, 140, w - 230, 220], radius=10, fill=(15, 25, 35))

    # tail lights
    draw.rounded_rectangle([170, 260, 230, 330], radius=8, fill=(200, 30, 30))
    draw.rounded_rectangle([w - 230, 260, w - 170, 330], radius=8, fill=(200, 30, 30))

    # number plate (white rectangle with black border)
    plate_w, plate_h = 300, 90
    px = (w - plate_w) // 2
    py = h - 260
    draw.rectangle([px, py, px + plate_w, py + plate_h], fill=(255, 255, 255), outline=(20, 20, 20), width=4)

    f = font(34)
    bbox = draw.textbbox((0, 0), plate_text, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((px + (plate_w - tw) / 2, py + (plate_h - th) / 2 - bbox[1]), plate_text, fill=(10, 10, 10), font=f)

    img.save(os.path.join(OUT_DIR, filename))
    print(f"saved {filename}")


if __name__ == "__main__":
    for i, plate in enumerate(PLATES, start=1):
        make_vehicle_image(plate, f"vehicle_{i}.jpg")
