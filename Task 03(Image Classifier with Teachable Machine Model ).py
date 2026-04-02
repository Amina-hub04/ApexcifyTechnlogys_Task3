
from google.colab import files
import tensorflow as tf
import numpy as np
from PIL import Image

uploaded = files.upload()
interpreter = tf.lite.Interpreter(model_path="model_unquant.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

class_names = open("labels", "r").read().splitlines()

def classify_image(image_path):
    img = Image.open(image_path).convert("RGB").resize((224,224))
    img_array = np.expand_dims(np.array(img)/255.0, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    prediction = interpreter.get_tensor(output_details[0]['index'])[0]
    return class_names[np.argmax(prediction)], np.max(prediction)

uploaded = files.upload()
for fn in uploaded.keys():
    label, conf = classify_image(fn)
    print("Image:", fn, "| Prediction:", label, "| Confidence:", round(conf,2))
