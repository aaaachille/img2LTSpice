from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_DIR / "models" / "yolo26s.pt"
DATA_PATH = PROJECT_DIR / "dataset" / "data.yaml"

model = YOLO(str(MODEL_PATH))

model.train(
    data=str(DATA_PATH),
    epochs=100,
    imgsz=640,
    batch=4,
    device="cpu",
    project=str(PROJECT_DIR / "runs_avec_transi"),
    name="premier_test_avec_transi"
)