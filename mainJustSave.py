import os
import re

import cv2
import torch
from paddleocr import PaddleOCR
from ultralytics import YOLO

# Configuración para Wayland/Sway
os.environ["QT_QPA_PLATFORM"] = "xcb"

# Forzar uso de CPU
torch.cuda.is_available = lambda: False

# Cargar imagen
image_path = "./inputs/frontier_up.jpg"
image = cv2.imread(image_path)

if image is None:
    print(f"Error: No se pudo cargar {image_path}")
    exit()

print(f"Imagen cargada: {image.shape}")

# Inicializar modelos
model = YOLO("licensePlate.pt")
ocr = PaddleOCR(lang="en", show_log=False)

# Detección YOLO
print("Ejecutando detección...")
results = model(image)

# Procesar resultados
boxes_data = results[0].boxes
print("\n=== RESULTADOS DETECCIÓN ===")
print(boxes_data)

if boxes_data is not None and len(boxes_data) > 0:
    print(f"\nSe detectaron {len(boxes_data)} placa(s):")

    for i, box in enumerate(boxes_data):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = box.conf[0].cpu().numpy()

        print(f"Placa {i + 1}:")
        print(f"  Coordenadas: ({x1:.1f}, {y1:.1f}) - ({x2:.1f}, {y2:.1f})")
        print(f"  Confianza: {conf:.3f}")

        # Dibujar en imagen
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
        cv2.putText(
            image,
            f"Plate {conf:.2f}",
            (int(x1), int(y1) - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        # OCR en la placa detectada
        plate_region = image[int(y1) : int(y2), int(x1) : int(x2)]
        if plate_region.size > 0:
            try:
                ocr_result = ocr.ocr(plate_region, cls=True)
                if ocr_result and ocr_result[0]:
                    text = ocr_result[0][0][1][0]
                    ocr_conf = ocr_result[0][0][1][1]
                    print(f"  Texto detectado: '{text}' (conf: {ocr_conf:.3f})")

                    # Añadir texto OCR a la imagen
                    cv2.putText(
                        image,
                        f"OCR: {text}",
                        (int(x1), int(y2) + 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 0, 0),
                        2,
                    )
            except Exception as e:
                print(f"  Error en OCR: {e}")

# Guardar resultado
output_dir = "./outputs"
os.makedirs(output_dir, exist_ok=True)
output_path = f"{output_dir}/detection_result.jpg"

cv2.imwrite(output_path, image)
print(f"\n✅ Resultado guardado en: {output_path}")

# Crear una versión redimensionada para posible visualización
resized_output = f"{output_dir}/detection_result_resized.jpg"
resized_image = cv2.resize(image, (720, int(720 * image.shape[0] / image.shape[1])))
cv2.imwrite(resized_output, resized_image)
print(f"✅ Versión redimensionada: {resized_output}")

print("\n🎉 Proceso completado exitosamente!")
