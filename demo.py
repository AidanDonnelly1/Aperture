import random
from pathlib import Path
from ultralytics import YOLO
import cv2

WEIGHTS = "final_model.pt"
IMAGES_DIR = Path("dataset/test")
N = 10

model = YOLO(WEIGHTS)

images = list(IMAGES_DIR.glob("*.jpg"))
if not images:
    print(f"No images found in {IMAGES_DIR}")
    exit()

sample = random.sample(images, min(N, len(images)))
print(f"\nRunning inference on {len(sample)} images. Press any key in the image window to advance.\n")

for i, img_path in enumerate(sample):
    results = model(str(img_path))
    print(f"[{i+1}/{len(sample)}] {img_path.name}: {results[0].verbose()}")
    annotated = results[0].plot()
    cv2.imshow(f"Aperture Demo [{i+1}/{len(sample)}]", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("Done.")
