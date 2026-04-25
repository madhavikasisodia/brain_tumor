from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Dense
import os

app = Flask(__name__)

# ── Fix: subclass Dense to silently drop 'quantization_config' ──
class PatchedDense(Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

    @classmethod
    def from_config(cls, config):
        config.pop("quantization_config", None)
        return super().from_config(config)


MODEL_PATH = "brain_tumor_model1.h5"
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"Dense": PatchedDense},
    compile=False
)

IMG_HEIGHT = 256
IMG_WIDTH = 256

labels = ["glioma", "meningioma", "notumor", "pituitary"]


def prepare_image(path):
    img = image.load_img(path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files["file"]

        if not file or file.filename == "":
            return render_template("index.html", error="No file selected.")

        upload_folder = os.path.join("static", "uploads")
        os.makedirs(upload_folder, exist_ok=True)

        filepath = os.path.join(upload_folder, file.filename)
        file.save(filepath)

        img = prepare_image(filepath)

        preds = model.predict(img)

        predicted_class = labels[np.argmax(preds)]
        confidence = float(np.max(preds))

        return render_template(
            "index.html",
            prediction=predicted_class,
            confidence=f"{confidence * 100:.2f}",
            img_path=filepath.replace("\\", "/")
        )

    except Exception as e:
        return render_template("index.html", error=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)