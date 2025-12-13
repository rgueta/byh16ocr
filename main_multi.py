import csv
import os
import re

import cv2

# import imutils
import torch
from paddleocr import PaddleOCR
from typing_extensions import Text
from ultralytics import YOLO

# Configurar para evitar problemas de Qt
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["DISPLAY"] = ":0"

# Forzar uso de CPU
torch.cuda.is_available = lambda: False

# Inicializar modelos
model = YOLO("licensePlate.pt")
ocr = PaddleOCR(use_angle_cls=True, lang="en")  # OCR con correccion de inclinacion

# Configurar rutas
INPUT_FOLDER = "./inputs/"
OUTPUT_FOLDER = "./outputs/"
CSV_FILE = "./results.csv"

# Crear carpeta de outputs si no existe
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def save_detection_result(img, filename):
    """Guardar imagen en lugar de mostrarla"""
    output_path = os.path.join(OUTPUT_FOLDER, filename)
    cv2.imwrite(output_path, img)
    print(f"Resultado guardado en: {filename}")


def esPortaPlaca(texto):
    coinsidencias = [
        "ensenada",
        "tijuana",
        "mexicali",
        "tecate",
        "rosarito",
        "baja california",
        "b.c.",
        "b.c",
        "bc",
        "nissan",
        "toyota",
        "ford",
        "chevrolet",
        "volkswagen",
        "honda",
        "mazda",
        "kia",
        "hyundai",
        "bmw",
        "mercedes",
        "dealer",
        "concesionario",
        "auto",
        "motors",
        "el mejor",
        "la mejor",
        "precio",
        "calidad",
        "seguro",
        "clasico",
    ]
    for item in coinsidencias:
        if item in texto.lower():
            return True

    return False


def tienePatron(texts):
    patterns = [
        r"^[A-Z]{3}-?\d{3}-?[A-Z]$",  # ABC-123-A (nuevo formato)
        r"^[A-Z]{3}-?\d{3}-$",  # ABC-123-
        r"^[A-Z]{3}-?\d{3}$",  # ABC-123 (viejos formatos)
        r"^[A-Z]{2}-?\d{2}-?\d{3}$",  # AB-12-123 (viejos formatos)
        r"^\d{2}[A-Z]{3}?\d{1}$",  # Moto (12ABC3)
        r"^\d{3}-[A-Z]{3}$",  # Vehículos federales: 123-ABC
        r"^[A-Z]{2}-?\d{2}-?\d{3}$",  # Otros estados mexicanos: AB-12-345
        r"^[A-Z]{2}-?\d{3}$",  # Placas especiales: CD-123 (Cuerpo Diplomático)
        r"^PR-?\d{3}-[A-Z]{2}$",  # Placas de prueba: PR-123-AB
    ]

    # # Limpiar el texto (quitar espacios, puntos innecesarios)
    # texto_limpio = re.sub(r"[^A-Z0-9\-]", "", texts)

    for text in texts:
        for p in patterns:
            if re.match(p, text):
                return text
    return None


def procesar_imagen(image_path):
    """Procesa una imagen individual y retorna los resultados"""
    print(f"Procesando: {image_path}")

    # Cargar imagen
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: No se pudo cargar la imagen {image_path}")
        return None

    filename = os.path.basename(image_path)
    PlacaDetectada = None
    PortaPlacaDetectado = False
    TextoOCR = ""
    Confianza = 0.0

    # Ejecutar YOLO sobre la imagen
    results = model(image)

    # Resultados
    for result in results:
        # Filtrar solo las detecciones de clase "placa" (cls == 0)
        index_plates = (result.boxes.cls == 0).nonzero(as_tuple=True)[0]

        for idx in index_plates:
            # Obtener confianza de la caja
            conf = result.boxes.conf[idx].item()
            if conf > 0.7:
                Confianza = conf
                # Obtener las coordenadas de la caja
                xyxy = result.boxes.xyxy[idx].squeeze().tolist()
                x1, y1 = int(xyxy[0]), int(xyxy[1])
                x2, y2 = int(xyxy[2]), int(xyxy[3])

                # Recortar imagen de la placa con padding
                plate_image = image[y1:y2, x1:x2]

                # Ejecutar OCR con PaddleOCR
                result_ocr = ocr.predict(cv2.cvtColor(plate_image, cv2.COLOR_BGR2RGB))

                # Ordenar los textos detectados de izquierda a derecha
                boxes = result_ocr[0]["rec_boxes"]
                texts = result_ocr[0]["rec_texts"]
                left_to_right = sorted(zip(boxes, texts), key=lambda x: min(x[0][::2]))

                TextoOCR = " ".join(texts)
                print(f"Texto detectado en {filename}: {texts}")

                # Verificar patrones de placa
                PlacaDetectada = tienePatron(texts)

                # Verificar si es porta placa
                if esPortaPlaca(TextoOCR):
                    PortaPlacaDetectado = True
                    print(f"Porta Placa detectado en {filename}: {TextoOCR}")

                # Guardar imagen de la placa detectada
                plate_filename = f"plate_{filename}"
                save_detection_result(plate_image, plate_filename)

                if PlacaDetectada:
                    break

    # Retornar resultados
    return {
        "archivo": filename,
        "placa_detectada": PlacaDetectada if PlacaDetectada else "",
        "porta_placa": "Sí" if PortaPlacaDetectado else "No",
        "texto_ocr": TextoOCR,
        "confianza": round(Confianza, 4),
        "estado": "Placa detectada" if PlacaDetectada else "Sin placa válida",
    }


def procesar_carpeta_completa():
    """Procesa todas las imágenes en la carpeta inputs y guarda resultados en CSV"""

    # Obtener lista de imágenes en la carpeta inputs
    extensiones_validas = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif")
    imagenes = [
        f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(extensiones_validas)
    ]

    if not imagenes:
        print("No se encontraron imágenes en la carpeta inputs/")
        return

    print(f"Se encontraron {len(imagenes)} imágenes para procesar")

    # Crear archivo CSV
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as csvfile:
        campos = [
            "archivo",
            "placa_detectada",
            "porta_placa",
            "texto_ocr",
            "confianza",
            "estado",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=campos)

        # Escribir encabezado
        writer.writeheader()

        # Procesar cada imagen
        for imagen in imagenes:
            imagen_path = os.path.join(INPUT_FOLDER, imagen)
            resultado = procesar_imagen(imagen_path)

            if resultado:
                writer.writerow(resultado)
                print(f"Resultado para {imagen}: {resultado['placa_detectada']}")
            else:
                # Escribir fila de error
                writer.writerow(
                    {
                        "archivo": imagen,
                        "placa_detectada": "",
                        "porta_placa": "No",
                        "texto_ocr": "Error al procesar imagen",
                        "confianza": 0.0,
                        "estado": "Error",
                    }
                )

    print(f"\nProcesamiento completado. Resultados guardados en: {CSV_FILE}")
    print(f"Total de imágenes procesadas: {len(imagenes)}")


# Ejecutar el procesamiento completo
if __name__ == "__main__":
    procesar_carpeta_completa()
