import cv2
import numpy as np
from PIL import Image

from models.yolo_wrapper import load_yolo, predict_yolo
from models.depth_anything_wrapper import load_depth_anything_v2, predict


image_path = "test\\test.jpg"
device = "cpu"

# Assumed camera: typical phone main camera (35 mm-equivalent focal length).
FOCAL_LENGTH_35MM = 26.0

image = Image.open(image_path).convert("RGB")
width, height = image.size

# Focal length in pixels (36 mm = width of a full-frame sensor).
focal_px = (FOCAL_LENGTH_35MM / 36.0) * width

# Detect objects.
yolo_model = load_yolo("weights\\yolo26n.pt")
result = predict_yolo(yolo_model, image)

# Predict depth and align it with the original image.
depth_model, processor = load_depth_anything_v2(device=device)
depth = predict(depth_model, processor, image, device=device)
depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)

output = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

# Scale drawing sizes with the image so text is readable.
font_scale = width / 1500
thickness = max(2, int(font_scale * 2))
font = cv2.FONT_HERSHEY_SIMPLEX

for box in result.boxes:
    name = result.names[int(box.cls.item())]

    x1, y1, x2, y2 = box.xyxy[0].tolist()
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(x2)), min(height, int(y2))

    region = depth[y1:y2, x1:x2]
    valid = region[np.isfinite(region) & (region > 0)]
    if valid.size == 0:
        continue

    z = float(np.median(valid))
    real_w = (x2 - x1) * z / focal_px
    real_h = (y2 - y1) * z / focal_px

    label = f"{name} D:{z:.1f}m W:{real_w:.1f}m H:{real_h:.1f}m"
    print(label)

    # Box.
    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), thickness)

    # Filled background behind the text.
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    ty = max(y1, th + baseline)
    cv2.rectangle(output, (x1, ty - th - baseline), (x1 + tw, ty), (0, 255, 0), -1)
    cv2.putText(output, label, (x1, ty - baseline), font, font_scale, (0, 0, 0), thickness)

output_path = "test\\combined_output.jpg"
if not cv2.imwrite(output_path, output):
    raise OSError(f"Could not save image to {output_path}")
print(f"Saved result to {output_path}")