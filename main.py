from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from ultralytics import YOLO
from paddleocr import PaddleOCR
from PIL import Image
import numpy as np
import io
import base64
import cv2
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime, timezone

# QUÉ: Inicializamos la aplicación FastAPI.
# POR QUÉ: Es el servidor web que recibe imágenes del cliente y devuelve los resultados del pipeline.
app = FastAPI(title="ANPR Demo")

# QUÉ: Cargamos el modelo YOLO con pesos específicos para detección de placas.
# POR QUÉ: Sin el fine-tuning, YOLO solo detectaría los objetos genéricos de su entrenamiento original.
model = YOLO("models/license-plate-finetune-v1x.pt")

# QUÉ: Inicializamos PaddleOCR desactivando módulos de análisis de documentos complejos.
# POR QUÉ: Clasificación de orientación, deswarping y MKLDNN son innecesarios para placas y solo agregan latencia.
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,
    lang="en",
)

MONGO_URI = "mongodb://localhost:27017"
_client = AsyncIOMotorClient(MONGO_URI)
_db = _client["placas"]
col_autorizadas = _db["placas_autorizadas"]
col_logs = _db["logs_acceso"]

# QUÉ: Descripciones de cada etapa del pipeline de preprocesamiento.
# POR QUÉ: Se inyectan en el HTML del endpoint visual para que el usuario entienda qué hace cada transformación.
STEP_DESCRIPTIONS = {
    "0_original": "Recorte detectado por YOLO. Este es el punto de partida del OCR.",
    "1_grayscale": "Conversión a escala de grises. El OCR no necesita color y reduce ruido.",
    "2_upscaled": "Upscale 3x con interpolación cúbica. PaddleOCR rinde mejor con caracteres grandes (>32px de altura).",
    "3_denoised": "Filtro bilateral. Reduce ruido preservando los bordes de las letras.",
    "4_clahe": "CLAHE (Contrast Limited Adaptive Histogram Equalization). Levanta contraste local sin saturar.",
    "5_sharpened": "Sharpening con kernel laplaciano. Realza bordes para distinguir mejor caracteres similares (0/O, 1/I, 5/S).",
}


async def verrificar_y_loguear(plate: dict) -> bool:
    texto = plate["plate_text"]

    if not texto:
        tipo = "no_reconocido"
        autorizado = False
    else:
        existe = await col_autorizadas.find_one({"placa": texto})
        autorizado = existe is not None
        tipo = "autorizado" if autorizado else "no_autorizada"

    await col_logs.insert_one({
        "tipo": tipo,
        "placa": texto or None,
        "bbox": plate["bbox"],
        "detection_confidence": plate["detection_confidence"],
        "ocr_confidence": plate["ocr_confidence"],
        "timestamp": datetime.now(timezone.utc),
    })

    return autorizado


# QUÉ: Convertimos un array NumPy a cadena Base64 en JPEG.
# POR QUÉ: El endpoint visual embebe las imágenes directamente en el HTML como data URIs.
def to_base64(img):
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    _, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf.tobytes()).decode()


# QUÉ: Aplicamos una cadena de transformaciones al recorte de la placa, guardando cada etapa intermedia.
# POR QUÉ: Cada paso ataca un factor distinto que degrada la legibilidad (resolución, ruido, contraste, nitidez).
def preprocess_pipeline(crop_rgb):
    steps = {}
    steps["0_original"] = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)

    # QUÉ: Convertimos a escala de grises.
    # POR QUÉ: El color no aporta información útil para leer caracteres y aumenta el costo de los pasos siguientes.
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    steps["1_grayscale"] = gray

    # QUÉ: Ampliamos la imagen 3x con interpolación cúbica.
    # POR QUÉ: Placas pequeñas o lejanas quedan bajo el umbral mínimo de altura de carácter que requiere PaddleOCR.
    upscaled = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    steps["2_upscaled"] = upscaled

    # QUÉ: Aplicamos un filtro bilateral para reducir ruido.
    # POR QUÉ: El upscale magnifica el ruido de sensor; el filtro bilateral lo suaviza sin difuminar los bordes de los caracteres.
    denoised = cv2.bilateralFilter(upscaled, d=9, sigmaColor=75, sigmaSpace=75)
    steps["3_denoised"] = denoised

    # QUÉ: Aplicamos CLAHE para mejorar el contraste de forma local.
    # POR QUÉ: Placas en contraluz o sombras tienen zonas con contraste muy bajo que CLAHE corrige sin sobreexponer el resto.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    steps["4_clahe"] = contrast

    # QUÉ: Aplicamos un kernel laplaciano de sharpening.
    # POR QUÉ: Restaura los bordes suavizados por el filtro bilateral y ayuda al OCR a distinguir caracteres similares (0/O, 1/I).
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(contrast, -1, kernel)
    steps["5_sharpened"] = sharpened

    return steps, sharpened


# QUÉ: Ejecutamos PaddleOCR y extraemos el texto de la región con mayor altura de carácter.
# POR QUÉ: Una placa puede tener textos secundarios (stickers, sellos); la mayor altura corresponde al número principal.
def run_ocr(img_gray):
    img_3ch = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    result = ocr.predict(img_3ch)

    if not result or len(result) == 0:
        return "", 0.0

    res = result[0]
    texts = res.get("rec_texts", [])
    scores = res.get("rec_scores", [])
    polys = res.get("rec_polys", [])

    if len(texts) == 0:
        return "", 0.0

    def poly_height(poly):
        ys = [p[1] for p in poly]
        return max(ys) - min(ys)

    heights = [poly_height(p) for p in polys]
    best_idx = heights.index(max(heights))

    # QUÉ: Normalizamos el texto conservando solo caracteres alfanuméricos y guiones.
    # POR QUÉ: El OCR puede introducir espacios o signos de puntuación que no forman parte del número de placa.
    text = texts[best_idx].upper().replace(" ", "")
    text = "".join(c for c in text if c.isalnum() or c == "-")
    confidence = float(scores[best_idx])
    return text, confidence


# QUÉ: Orquestamos detección YOLO, preprocesamiento y OCR para cada placa encontrada en la imagen.
# POR QUÉ: Centralizamos la lógica compartida entre los dos endpoints para evitar duplicación de código.
def process_image(img_rgb):
    results = model(img_rgb, verbose=False)[0]
    plates = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        det_conf = float(box.conf[0])

        crop = img_rgb[y1:y2, x1:x2]
        steps, final_img = preprocess_pipeline(crop)
        plate_text, ocr_conf = run_ocr(final_img)

        plates.append({
            "bbox": [x1, y1, x2, y2],
            "detection_confidence": round(det_conf, 3),
            "plate_text": plate_text,
            "ocr_confidence": round(ocr_conf, 3),
            "steps": steps,
        })

    return plates


# QUÉ: Endpoint que devuelve los resultados en JSON limpio, sin imágenes.
# POR QUÉ: Para integraciones programáticas donde solo se necesitan los datos, no la visualización del pipeline.
@app.post("/detect-plate")
async def detect_plate(image: UploadFile = File(...)):
    if not image.content_type.startswith("image/"):
        raise HTTPException(400, "El archivo debe ser una imagen")

    contents = await image.read()
    img = np.array(Image.open(io.BytesIO(contents)).convert("RGB"))

    plates = process_image(img)

    if not plates:
        await col_logs.insert_one({
            "tipo": "no_reconocida",
            "placa": None,
            "bbox": None,
            "detection_confidence": None,
            "ocr_confidence": None,
            "timestamp": datetime.now(timezone.utc),
        })

    resultados = []
    for plate in plates:
        autorizado = await verrificar_y_loguear(plate)
        resultados.append({
            "bbox": plate["bbox"],
            "detection_confidence": plate["detection_confidence"],
            "plate_text": plate["plate_text"],
            "ocr_confidence": plate["ocr_confidence"],
            "autorizada": autorizado,
        })

    return {"count": len(plates), "plates": resultados}


# QUÉ: Endpoint que devuelve una página HTML con el pipeline visual completo.
# POR QUÉ: Para depuración y demostración; permite inspeccionar cada etapa sin herramientas externas.
@app.post("/detect-plate-visual", response_class=HTMLResponse)
async def detect_plate_visual(image: UploadFile = File(...)):
    if not image.content_type.startswith("image/"):
        raise HTTPException(400, "El archivo debe ser una imagen")

    contents = await image.read()
    img = np.array(Image.open(io.BytesIO(contents)).convert("RGB"))

    plates = process_image(img)
    return render_html(plates)


def render_html(plates):
    if not plates:
        body = '<div class="empty">No se detectaron placas en la imagen.</div>'
    else:
        body = "".join(render_plate_card(i, p) for i, p in enumerate(plates, 1))

    return f"""<!DOCTYPE html>
<html lang="es">
  ... (HTML sin cambios)
</html>"""


def render_plate_card(idx, plate):
    text = plate["plate_text"] or '<span class="empty-text">[no reconocida]</span>'
    det_conf = plate["detection_confidence"]
    ocr_conf = plate["ocr_confidence"]

    # QUÉ: Asignamos una clase CSS de color según el umbral de confianza.
    # POR QUÉ: Verde ≥85%, naranja ≥60%, rojo por debajo — convención semafórica para identificar resultados dudosos de un vistazo.
    def conf_class(v):
        if v >= 0.85: return "conf-good"
        if v >= 0.6: return "conf-mid"
        return "conf-low"

    steps_html = "".join(
        f"""
        <div class="step">
          <div class="step-head">
            <span class="step-num">{i}</span>
            <span class="step-name">{name.split('_', 1)[1].replace('_', ' ').title()}</span>
          </div>
          <img src="data:image/jpeg;base64,{to_base64(img)}" alt="{name}">
          <div class="step-desc">{STEP_DESCRIPTIONS.get(name, '')}</div>
        </div>
        """
        for i, (name, img) in enumerate(plate["steps"].items())
    )

    return f"""
    <div class="plate-card">
      <div class="plate-header">
        <div>
          <div class="meta">Placa #{idx} · bbox {plate["bbox"]}</div>
          <div class="plate-text">{text}</div>
        </div>
        <div class="confidences">
          <div class="conf">
            <div class="conf-label">Detección YOLO</div>
            <div class="conf-value {conf_class(det_conf)}">{det_conf:.1%}</div>
          </div>
          <div class="conf">
            <div class="conf-label">OCR</div>
            <div class="conf-value {conf_class(ocr_conf)}">{ocr_conf:.1%}</div>
          </div>
        </div>
      </div>
      <div class="pipeline">{steps_html}</div>
    </div>
    """