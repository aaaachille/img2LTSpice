import json
from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_DIR / "runs" / "premier_test-3" / "weights" / "best.pt"
IMAGE_PATH = PROJECT_DIR / "dataset" / "test" / "images" / "img_05.png"
OUTPUT_DIR = PROJECT_DIR / "runs" / "predictions" / "test_image"

model = YOLO(str(MODEL_PATH))

results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    save=True,
    project=str(OUTPUT_DIR.parent),
    name=OUTPUT_DIR.name,
    exist_ok=True
)

for resultat in results:
    # Récupération des dimensions originales (hauteur, largeur)
    orig_h, orig_w = resultat.orig_shape

    detections = []
    for box in resultat.boxes:
        class_id = int(box.cls.item())
        class_name = model.names[class_id]
        confidence = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(confidence, 4),
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
        })

    output_data = {
        "image_path": str(IMAGE_PATH),
        "image_width": orig_w,
        "image_height": orig_h,
        "detections": detections
    }

    json_path = OUTPUT_DIR / f"{IMAGE_PATH.stem}_predictions.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    print(f"{len(detections)} composants détectés.")
    print(f"Prédictions sauvegardées dans : {json_path}")