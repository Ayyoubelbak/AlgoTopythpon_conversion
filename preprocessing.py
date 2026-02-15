import cv2
import numpy as np


def preprocess_phone_image(image_path, save_path=None):

    image = cv2.imread(image_path)

    if image is None:
        print("Erreur chargement image")
        return None

    print("Image chargée ✔")

    # 1️⃣ Correction luminosité globale
    image = cv2.convertScaleAbs(image, alpha=1.5, beta=30)

    # 2️⃣ Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3️⃣ CLAHE (très important ici)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # 4️⃣ Filtrage bruit léger
    blur = cv2.GaussianBlur(enhanced, (3,3), 0)

    # 5️⃣ OTSU au lieu de adaptive
    _, binary = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 6️⃣ Inversion si nécessaire (texte noir sur fond blanc)
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    # 7️⃣ Nettoyage morphologique léger
    kernel = np.ones((2,2), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    if save_path:
        cv2.imwrite(save_path, cleaned)

    return cleaned



if __name__ == "__main__":

    input_path = "C:\\Users\\User\Downloads\\43.jpeg"          # Mets ici ton image téléphone
    output_path = "OutputImage\\output_processed.jpg"

    preprocess_phone_image(input_path, output_path)

    print("Preprocessing terminé ✅")
