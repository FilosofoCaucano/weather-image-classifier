import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)
CORS(app)

# Asegúrate de que esta lista esté en el orden correcto como se definió durante el entrenamiento
CLASSES = [
    'dew', 'fogsmog', 'frost', 'glaze', 'hail', 
    'lightning', 'rain', 'rainbow', 'rime', 'sandstorm', 'snow'
]

# Path to the trained model. The training notebook (model/ModeloImagenClima2.ipynb)
# saves it to model/model/model/climate_classifier_v3.h5; override with MODEL_PATH.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "model", "model", "model", "climate_classifier_v3.h5"),
)

def build_model(num_classes):
    """Same architecture as the training notebook. Keras 3 cannot rebuild this
    network from the .h5 file, so only the weights are loaded from it."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(128, 128, 3), include_top=False, weights=None
    )
    base_model.trainable = False  # As in training; it also sets the weight order
    return tf.keras.Sequential([
        tf.keras.Input(shape=(128, 128, 3)),
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

try:
    model = build_model(len(CLASSES))
    model.load_weights(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Error al cargar el modelo desde {MODEL_PATH}: {e}")

def predict_image(image):
    image = image.resize((128, 128))
    # Same preprocessing as in training (MobileNetV2 scales pixels to [-1, 1])
    image = preprocess_input(np.array(image, dtype=np.float32))
    image = np.expand_dims(image, axis=0)
    predictions = model.predict(image)
    class_index = np.argmax(predictions)
    confidence = round(float(np.max(predictions)) * 100, 2)
    return CLASSES[class_index], confidence

@app.route("/api/image-classification", methods=["POST"])
def classify_image():
    if "file" not in request.files:
        return jsonify({"error": "No se subió ninguna imagen"}), 400
    file = request.files["file"]
    try:
        image = Image.open(file.stream).convert("RGB")
        class_name, confidence = predict_image(image)
        return jsonify({"class": class_name, "confidence": confidence}), 200
    except UnidentifiedImageError:
        return jsonify({"error": "El archivo proporcionado no es una imagen válida"}), 400
    except Exception as e:
        return jsonify({"error": f"Error inesperado: {e}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
