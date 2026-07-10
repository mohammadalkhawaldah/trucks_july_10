from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
TRUCK_MODEL_PATH = BASE_DIR / r"/home/waste/waste_project/truk_pipline-main/weights/yolo_segmentation" / "best.pt"
SIZE_MODEL_PATH = BASE_DIR / "Yolo-wight" / "best_size_March_25.pt"

truck_model = YOLO(str(TRUCK_MODEL_PATH))
size_model = YOLO(str(SIZE_MODEL_PATH))

def print_model_classes(name, model):
    print(f"\n{name} classes:")
    classes = model.names
    if isinstance(classes, dict):
        for idx, label in classes.items():
            print(idx, label)
    else:
        for idx, label in enumerate(classes):
            print(idx, label)

print_model_classes("Truck model", truck_model)
print_model_classes("Size/segmentation model", size_model)