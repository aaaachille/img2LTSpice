
import cv2
import numpy as np
from pathlib import Path

INPUT_DIR = Path("../img_a_traiter")
OUTPUT_DIR = Path("../resultats_preprocessing")

OUTPUT_DIR.mkdir(exist_ok=True)


for element in INPUT_DIR.iterdir():
    image = cv2.imread(element)
    print(f"{element.name}")

    if image is None:
        print(f"Fichier non trouvé : {element}")
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )
    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{element.name}"),
        otsu
    )

print("Traitement terminé !")
print(f"Résultats disponibles dans : {OUTPUT_DIR}")
