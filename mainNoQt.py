import os
import re

import cv2
import imutils
import torch
from paddleocr import PaddleOCR
from ultralytics import YOLO

# Configurar para evitar problemas de Qt
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["DISPLAY"] = ":0"

# Forzar uso de CPU
torch.cuda.is_available = lambda: False

# Cargar imagen de entrada
image = cv2.imread("./inputs/frontier_up.jpg")

if image is None:
    print("Error: No se pudo cargar la imagen")
    exit()

# Inicializar modelos
model = YOLO("licensePlate.pt")
ocr = PaddleOCR(lang="en")  # Eliminamos use_angle_cls (está deprecado)

# Ejecutar YOLO sobre la imagen
results = model(image)
print("Detecciones YOLO:")
print(results[0].boxes)

# Procesar y dibujar las detecciones
if results[0].boxes is not None:
    boxes = results[0].boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = box.conf[0].cpu().numpy()

        # Dibujar bounding box
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
        cv2.putText(
            image,
            f"Plate: {conf:.2f}",
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

# Guardar imagen en lugar de mostrarla
output_path = "./outputs/detection_result.jpg"
os.makedirs("./outputs", exist_ok=True)
cv2.imwrite(output_path, image)
print(f"Imagen guardada en: {output_path}")

# Intentar mostrar (puede fallar en Wayland)
try:
    display_image = imutils.resize(image, width=720)
    cv2.imshow("Image", display_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
except Exception as e:
    print(f"No se pudo mostrar la ventana (normal en Wayland): {e}")
    print(f"Revisa la imagen guardada en: {output_path}")
