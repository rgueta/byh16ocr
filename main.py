import os
import re

import cv2
import imutils
import torch
from paddleocr import PaddleOCR
from typing_extensions import Text
from ultralytics import YOLO

PlacaDetectada = None

# Configurar para evitar problemas de Qt
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["DISPLAY"] = ":0"

# Forzar uso de CPU
torch.cuda.is_available = lambda: False

# Cargar imagen de entrada
image = cv2.imread("./inputs/xtrail_near.jpg")

# Inicializar modelos
model = YOLO("licensePlate.pt")
ocr = PaddleOCR(use_angle_cls=True, lang="en")  # OCR con correccion de inclinacion


def save_detection_result(img, filename="detection_result.jpg"):
    output_path = "./outputs/" + filename
    os.makedirs("./outputs", exist_ok=True)
    """Guardar imagen en lugar de mostrarla"""
    cv2.imwrite(output_path, img)
    print(f"Resultado guardado en: {filename}")


def esPortaPlaca(texto):
    coinsidencias = ["ensenada", "tijuana", "juana", "nissan", "ford", "volkwagen"]
    for item in coinsidencias:
        if item in texto:
            return True
        else:
            return False


def tienePatron(texts):
    patterns = [
        r"^[A-Z]{3}-\d{3}-[A-Z]$",  # ABC-123-A
        r"^[A-Z]{3}-\d{3}-$",  # ABC-123-
        r"^[A-Z]{2}-\d{2}-\d{3}$",  # AB-12-123
        r"^[A-Z][0-9]{3}[A-Z]$",  # Moto
    ]

    for text in texts:
        for p in patterns:
            if re.match(p, text):
                return text
    return None


# Ejecutar YOLO sobre la imagen
results = model(image)
# print(results[0].boxes)


# Resultados
for result in results:
    # Filtrar solo las detecciones de clase "placa" (cls == 0)
    index_plates = (result.boxes.cls == 0).nonzero(as_tuple=True)[0]
    # print(index_plates)
    for idx in index_plates:
        # Obtener confianza de la caja
        conf = result.boxes.conf[idx].item()
        if conf > 0.7:
            # Obtener las coordenadas de la caja
            xyxy = result.boxes.xyxy[idx].squeeze().tolist()
            x1, y1 = int(xyxy[0]), int(xyxy[1])
            x2, y2 = int(xyxy[2]), int(xyxy[3])

            # Recortar imagen de la placa con padding
            plate_image = image[y1:y2, x1:x2]

            # Ejecutar OCR con PaddleOCR
            result_ocr = ocr.predict(cv2.cvtColor(plate_image, cv2.COLOR_BGR2RGB))
            # print(f"Resultado: {result_ocr}")

            # Ordenar los textos detectados de izquierda a derecha
            boxes = result_ocr[0]["rec_boxes"]
            texts = result_ocr[0]["rec_texts"]
            left_to_right = sorted(zip(boxes, texts), key=lambda x: min(x[0][::2]))
            print(f"texts: {texts}")
            # print(f"left_to_right: {left_to_right}")
            PlacaDetectada = tienePatron(texts)
            if PlacaDetectada:
                break

            # if esPortaPlaca(texts.lower()):
            #     print(f"Porta Placa: {texts}")
            # else:
            #     print(f"Placa: {texts}")

            # Filtrar por whitelist (solo letras mayusculas y numero)
            whitelist_pattern = re.compile(r"^[A-Z0-9]+$")
            left_to_right = "".join([t for _, t in left_to_right])

            output_text = "".join(
                [t for t in left_to_right if whitelist_pattern.fullmatch(t)]
            )
            # print(f"output_text:  {output_text}")

            # cv2.imshow("plate_image", plate_image)
            # save_detection_result(plate_image, "Plate_image")
            #


if PlacaDetectada:
    print(f"Placa: {PlacaDetectada}")
else:
    print("No se detecto placa")

# Mostrar imagen final
# cv2.imshow("Image", imutils.resize(image, width=720))
# cv2.waitKey(0)
# cv2.destroyAllWindows()
