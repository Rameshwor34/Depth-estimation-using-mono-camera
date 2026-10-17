
from ultralytics import YOLO


def load_yolo(model_name="yolo26n.pt"):
    model = YOLO(model_name)
    return model


def predict_yolo(model, image):
    results = model.predict(source=image, verbose=False)
    return results[0]
