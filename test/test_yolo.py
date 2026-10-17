import sys

from models.yolo_wrapper import load_yolo, predict_yolo

image_path= "test/test.jpg"

model = load_yolo("weights\\yolo26n.pt")
result = predict_yolo(model, image_path)

print(f"Image size (h, w): {result.orig_shape}")
print(f"Detections: {len(result.boxes)}")
print("-" * 30)

for box in result.boxes:
    class_id = int(box.cls.item())
    confidence = float(box.conf.item())
    x1, y1, x2, y2 = box.xyxy[0].tolist()

    print(f"Object: {result.names[class_id]}")
    print(f"Confidence: {confidence:.2f}")
    print(f"Bounding box: ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
    print("-" * 30)

result.save(filename="test/yolo_output888.jpg")
print("Saved annotated image to yolo_output.jpg")
