from flask import Flask, render_template, request, url_for
import os
import uuid
import json
import numpy as np
import tensorflow as tf

from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Folders
UPLOAD_FOLDER = os.path.join("static", "uploads")
MODEL_FOLDER = "model_tflite"
DATA_FOLDER = "data"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# Food classes
class_names = [
    "apple_pie",
    "chicken_wings",
    "french_fries",
    "fried_rice",
    "hamburger",
    "ice_cream",
    "pancakes",
    "pizza",
    "samosa",
    "sushi"
]

# Load TFLite model
TFLITE_MODEL_PATH = os.path.join(
    MODEL_FOLDER, "food_model.tflite"
)

interpreter = tf.lite.Interpreter(
    model_path=TFLITE_MODEL_PATH
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("TFLITE MODEL LOADED SUCCESSFULLY", flush=True)

# Load nutrition data
with open(
    os.path.join(DATA_FOLDER, "nutrition.json"),
    "r",
    encoding="utf-8"
) as f:
    nutrition_data = json.load(f)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def predict_food(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    interpreter.set_tensor(
        input_details[0]["index"],
        image_array
    )

    interpreter.invoke()

    predictions = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    predicted_index = int(np.argmax(predictions))
    food_name = class_names[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    return food_name, confidence


@app.route("/", methods=["GET", "POST"])
def home():
    image_url = None
    message = None
    food_name = None
    confidence = None
    nutrition = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            if allowed_file(file.filename):
                original_name = secure_filename(file.filename)
                extension = original_name.rsplit(".", 1)[1].lower()
                filename = f"{uuid.uuid4().hex}.{extension}"

                filepath = os.path.join(UPLOAD_FOLDER, filename)
                file.save(filepath)

                image_url = url_for(
                    "static",
                    filename=f"uploads/{filename}"
                )

                try:
                    food_name, confidence = predict_food(filepath)
                    nutrition = nutrition_data.get(food_name)
                    message = "Food recognized successfully!"

                except Exception as error:
                    print("Prediction error:", error)
                    message = "Could not recognize the food image."

            else:
                message = "Please upload a valid image."

        else:
            message = "Please choose an image first."

    return render_template(
        "index.html",
        image_url=image_url,
        message=message,
        food_name=food_name,
        confidence=confidence,
        nutrition=nutrition
    )


if __name__ == "__main__":
    app.run(debug=True)