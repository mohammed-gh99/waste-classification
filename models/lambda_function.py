import io
import os
import urllib.request
import keras_image_helper.base as kih_base
import numpy as np
import onnxruntime as ort
from keras_image_helper import create_preprocessor
from PIL import Image
import json

# === دالة تحميل محسنة باستخدام urllib المدمجة مع User-Agent ===
def custom_download_image(url):
    req = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return Image.open(io.BytesIO(resp.read()))

# استبدال دالة التحميل الافتراضية
kih_base.download_image = custom_download_image
# ==========================================================

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "waste_classifier_mobilenet_v2.onnx"
)

def preprocess_pytorch_style(X):
    X = X.astype(np.float32) / 255.0
    X = X.transpose(0, 3, 1, 2)

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    ).reshape(1, 3, 1, 1)

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    ).reshape(1, 3, 1, 1)

    X = (X - mean) / std

    return X.astype(np.float32)

preprocessor = create_preprocessor(
    preprocess_pytorch_style,
    target_size=(224, 224)
)

def resize_with_padding(img):
    if img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size

    if w >= h:
        new_w, new_h = 224, round(h * 224 / w)
    else:
        new_w, new_h = round(w * 224 / h), 224

    img = img.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("RGB", (224, 224), (255, 255, 255))
    canvas.paste(img, ((224 - new_w) // 2, (224 - new_h) // 2))

    return canvas

preprocessor.resize_image = resize_with_padding

session = ort.InferenceSession(
    MODEL_NAME,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

classes = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

def predict(url):
    X = preprocessor.from_url(url)

    result = session.run(
        [output_name],
        {input_name: X}
    )

    logits = result[0][0]

    exp_scores = np.exp(logits - np.max(logits))
    probabilities = exp_scores / np.sum(exp_scores)

    return dict(zip(classes, probabilities.tolist()))

def lambda_handler(event, context):
    # معالجة الـ body في حال قادم من API Gateway (قد يكون بصيغة JSON string)
    if "body" in event:
        body = json.loads(event["body"]) if isinstance(event["body"], str) else event["body"]
        url = body.get("url")
    else:
        # في حال تم استدعاؤه بشكل مباشر كـ Test Event أو من boto3
        url = event.get("url")

    # تنفيذ التنبؤ الحقيقي باستخدام نموذج ONNX
    result_dict = predict(url)

    # إرجاع الاستجابة بالشكل المتوافق مع API Gateway
    return {
        'statusCode': 200,
        'headers': {
            'Content-Type': 'application/json'
        },
        'body': json.dumps(result_dict)
    }