import os
import base64
import uuid
import numpy as np
import cv2
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import gc  # Mantenemos el recolector para asegurar que Render libere RAM inmediatamente
from tensorflow.lite.python.interpreter import Interpreter as tflite

app = Flask(__name__)
CORS(app)

THRESHOLD_CONFIDENCE = 50  # si el modelo está menos seguro (en %), no se muestra nada

# Mismo orden que las carpetas del entrenamiento (alfabético en español)
CLASS_NAMES = [
    "battery",    # baterias
    "cardboard",  # carton
    "glass",      # cristal
    "can",        # latas
    "metal",      # metales
    "organic",    # organicos
    "others",     # otros
    "paper",      # papel
    "plastic",    # plasticos
    "clothes"     # ropa
]

# SAM 3 (en Roboflow) busca estos objetos sin necesitar entrenamiento. Se activa al
# definir ROBOFLOW_API_KEY en Render; sin ella se clasifica la foto completa.
ROBOFLOW_API_KEY = os.environ.get('ROBOFLOW_API_KEY', '')
DETECTOR_MIN_CONF = 0.35
CROP_MARGIN = 0.08  # margen extra alrededor del objeto, en cada lado
DETECTOR_PROMPTS = [  # en inglés, máximo 16
    "battery",
    "cardboard",
    "bottle",
    "jar",
    "container",
    "can",
    "aluminum foil",
    "cup",
    "food",
    "paper",
    "plastic bag",
    "wrapper",
    "shoe",
    "cutlery",
    "drinking glass",
    "clothes"  # solo cuenta si no hay ningún otro objeto (ver crop_object)
]

# Inicialización de variables para TF Lite
interpreter = None
input_details = None
output_details = None
IMG_SIZE = None  # se lee del modelo, para poder cambiarlo sin tocar el código
load_error = None
lock = threading.Lock()

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, 'model.tflite')  # <-- Apuntamos al nuevo archivo
    
    # Cargar el motor ultraligero de TF Lite
    interpreter = tflite(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    
    # Guardar las referencias de los túneles de entrada y salida de datos
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    IMG_SIZE = int(input_details[0]['shape'][1])

except Exception as e:
    load_error = str(e)

def crop_object(img):
    """Recorta el objeto más grande que encuentre SAM 3. Devuelve None si no hay ninguno."""
    if not ROBOFLOW_API_KEY:
        return img

    try:
        _, jpg = cv2.imencode('.jpg', img)
        response = requests.post(
            "https://serverless.roboflow.com/sam3/concept_segment",
            headers={'Authorization': f'Bearer {ROBOFLOW_API_KEY}'},
            json={
                'id': str(uuid.uuid4()),
                'image': {'type': 'base64', 'value': base64.b64encode(jpg.tobytes()).decode('ascii')},
                'prompts': [{'type': 'text', 'text': text} for text in DETECTOR_PROMPTS],
                'output_prob_thresh': DETECTOR_MIN_CONF,
                'format': 'polygon'
            },
            timeout=20
        )
        response.raise_for_status()

        # Cada objeto trae uno o más polígonos; los convertimos en una caja
        found = {}
        for i, prompt_result in enumerate(response.json()['prompt_results']):
            boxes = found.setdefault(DETECTOR_PROMPTS[prompt_result.get('prompt_index', i)], [])
            for prediction in prompt_result['predictions']:
                points = [point for polygon in prediction['masks'] for point in polygon]
                if points:
                    xs, ys = zip(*points)
                    boxes.append((min(xs), min(ys), max(xs), max(ys)))
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as e:
        # Si SAM 3 falla, clasificamos la foto completa
        status = getattr(getattr(e, 'response', None), 'status_code', None)
        app.logger.warning("SAM 3 no disponible: %s (HTTP %s)", type(e).__name__, status)
        return img

    # La ropa solo cuenta si no se encontró ningún otro objeto: así la que trae
    # puesta el usuario no le gana a lo que tiene en la mano
    clothes = found.pop("clothes", [])
    boxes = [box for group in found.values() for box in group] or clothes
    if not boxes:
        return None

    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    margin_x = (x2 - x1) * CROP_MARGIN
    margin_y = (y2 - y1) * CROP_MARGIN
    h, w = img.shape[:2]
    x1, x2 = max(int(x1 - margin_x), 0), min(int(x2 + margin_x), w)
    y1, y2 = max(int(y1 - margin_y), 0), min(int(y2 + margin_y), h)
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]

def prepare_image(file_stream):
    """Devuelve la matriz lista para el modelo, o None si no hay objeto en la foto."""
    file_bytes = np.frombuffer(file_stream.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("la imagen no es válida")

    img = crop_object(img)
    if img is None:
        return None

    h, w = img.shape[:2]
    top, bottom, left, right = 0, 0, 0, 0
    if w >= h:
        top = (w - h) // 2
        bottom = (w - h) - top
    else:
        left = (h - w) // 2
        right = (h - w) - left
    
    if any([top, bottom, left, right]):
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype('float32')
    
    # Importante: Como la normalización ya se grabó dentro del .tflite,
    # solo pasamos la matriz limpia (0-255).
    return np.expand_dims(img, axis=0)

@app.route('/predict', methods=['POST'])
def predict():
    if interpreter is None:
        return jsonify({'error': 'TF Lite Interpreter could not be loaded.', 'Details': load_error}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image sent'}), 400
    
    file = request.files['image']
    processed_img = None
    
    try:
        processed_img = prepare_image(file)
        if processed_img is None:
            return jsonify({'class': 'none', 'confidence': None})

        # Flujo de ejecución seguro con hilos (Threading Lock) para TF Lite
        with lock:
            # 1. Colocar la imagen en la ranura de entrada del intérprete
            interpreter.set_tensor(input_details[0]['index'], processed_img)
            
            # 2. Ejecutar la predicción matemática express
            interpreter.invoke()
            
            # 3. Extraer el resultado desde la ranura de salida
            predictions = interpreter.get_tensor(output_details[0]['index'])
            
        class_idx = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]) * 100)
        
        result = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else "Unknown"
        if confidence < THRESHOLD_CONFIDENCE:
            return jsonify({'class': 'none', 'confidence': None})

        return jsonify({
            'class': result,
            'confidence': f"{confidence:.2f}%"
        })
    except Exception as e:
        return jsonify({'error': f"Error durante la inferencia: {str(e)}"}), 500
    finally:
        if processed_img is not None:
            del processed_img
        gc.collect() # Obligamos a limpiar cualquier residuo en la RAM de Render

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 10000))
    app.run(host='0.0.0.0', port=port)
