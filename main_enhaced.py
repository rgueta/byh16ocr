import os
import re
from datetime import datetime

import cv2
import imutils
import torch
from paddleocr import PaddleOCR
from ultralytics import YOLO

# # Configurar para evitar problemas de Qt
# os.environ["QT_QPA_PLATFORM"] = "xcb"
# os.environ["DISPLAY"] = ":0"

# Forzar uso de CPU
torch.cuda.is_available = lambda: False

# Cargar imagen de entrada
image = cv2.imread("./inputs/frontier_up.jpg")

# Verificar que la imagen se cargó correctamente
if image is None:
    print("Error: No se pudo cargar la imagen ./inputs/frontier_up.jpg")
    exit()

# Inicializar modelos
model = YOLO("licensePlate.pt")
ocr = PaddleOCR(use_angle_cls=True, lang="en")  # OCR con correccion de inclinacion

# Crear directorio de salida
os.makedirs("./outputs", exist_ok=True)


def save_detection_result(img, filename_prefix="detection"):
    """Guardar imagen en lugar de mostrarla"""
    try:
        # Verificar que la imagen no esté vacía
        if img is None or img.size == 0:
            print(f"⚠️  Imagen vacía para {filename_prefix}, omitiendo guardado")
            return None

        # Generar nombre único con timestamp
        timestamp = datetime.now().strftime("%H%M%S_%f")
        filename = f"{filename_prefix}_{timestamp}.jpg"
        output_path = os.path.join("./outputs", filename)

        # Guardar imagen
        success = cv2.imwrite(output_path, img)
        if success:
            print(f"✅ Resultado guardado en: {output_path}")
            return output_path
        else:
            print(f"❌ Error al guardar: {output_path}")
            return None

    except Exception as e:
        print(f"❌ Error en save_detection_result: {e}")
        return None


# Ejecutar YOLO sobre la imagen
results = model(image)
print(f"🔍 Detecciones encontradas: {len(results[0].boxes) if results else 0}")

# Contador para placas detectadas
plate_count = 0

# Procesar resultados
for result in results:
    # Filtrar solo las detecciones de clase "placa" (cls == 0)
    index_plates = (result.boxes.cls == 0).nonzero(as_tuple=True)[0]

    print(f"📋 Índices de placas encontrados: {len(index_plates)}")

    for idx in index_plates:
        # Obtener confianza de la caja
        conf = result.boxes.conf[idx].item()
        print(f"🎯 Confianza de detección: {conf:.2f}")

        if conf > 0.7:
            # Obtener las coordenadas de la caja
            xyxy = result.boxes.xyxy[idx].squeeze().tolist()
            x1, y1 = int(xyxy[0]), int(xyxy[1])
            x2, y2 = int(xyxy[2]), int(xyxy[3])

            print(f"📍 Coordenadas placa: ({x1}, {y1}) - ({x2}, {y2})")

            # Añadir padding y verificar límites
            padding = 5
            h, w = image.shape[:2]
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(w, x2 + padding)
            y2_pad = min(h, y2 + padding)

            # Recortar imagen de la placa con padding
            plate_image = image[y1_pad:y2_pad, x1_pad:x2_pad]

            # Verificar que el recorte no esté vacío
            if plate_image.size > 0:
                plate_count += 1
                # Dibujar rectángulo en la imagen original
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    image,
                    f"Placa {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

                # Guardar placa individual
                save_detection_result(plate_image, f"plate_{plate_count}")
            else:
                print("⚠️  Recorte de placa vacío, omitiendo")

# Guardar imagen completa con detecciones
if plate_count > 0:
    save_detection_result(image, "final_detection")
    print(f"🚗 Total de placas detectadas: {plate_count}")
else:
    print("🔍 No se encontraron placas con confianza > 0.7")

# Intentar mostrar solo si hay display disponible (opcional)
try:
    # Redimensionar para mostrar
    display_image = imutils.resize(image, width=720)
    cv2.imshow("Detección de Placas", display_image)
    cv2.waitKey(3000)  # Mostrar por 3 segundos
    cv2.destroyAllWindows()
except Exception as e:
    print(f"ℹ️  No se pudo mostrar ventana (normal en servidores): {e}")
    # Guardar imagen para verificación
    save_detection_result(image, "fallback_detection")
