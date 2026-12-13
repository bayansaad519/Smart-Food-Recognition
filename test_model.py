import json
import tensorflow as tf
from tensorflow.keras.models import model_from_json

# مسارات ملفات النموذج
CONFIG_PATH = "model/config.json"
WEIGHTS_PATH = "model/model.weights.h5"

try:
    # قراءة بنية النموذج
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        model_config = json.load(file)

    # إنشاء النموذج
    model = model_from_json(json.dumps(model_config))

    # تحميل الأوزان
    model.load_weights(WEIGHTS_PATH)

    print("Model loaded successfully!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

except Exception as error:
    print("Error loading model:")
    print(error)