import json
import os

import numpy as np
import onnxruntime as ort

from preprocessing import preprocess_image
from secure_download import (
    ImageSourceUnavailable,
    InvalidImageRequest,
    download_image,
)


MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "waste_classifier_mobilenet_v2.onnx"
)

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
    image = download_image(url)
    X = preprocess_image(image)[None, ...]

    result = session.run(
        [output_name],
        {input_name: X}
    )

    logits = result[0][0]

    exp_scores = np.exp(logits - np.max(logits))
    probabilities = exp_scores / np.sum(exp_scores)

    return dict(zip(classes, probabilities.tolist()))


def _extract_url(event):
    if not isinstance(event, dict):
        raise InvalidImageRequest(
            "The request must be a JSON object."
        )

    if "body" in event:
        body = event["body"]

        if isinstance(body, str):
            try:
                body = json.loads(body)
            except json.JSONDecodeError as exc:
                raise InvalidImageRequest(
                    "The request body must contain valid JSON."
                ) from exc

        if not isinstance(body, dict):
            raise InvalidImageRequest(
                "The request body must be a JSON object."
            )
    else:
        body = event

    url = body.get("url")

    if not isinstance(url, str) or not url.strip():
        raise InvalidImageRequest(
            "A non-empty image URL is required."
        )

    return url


def _response(status_code, payload):
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Cache-Control": "no-store"
        },
        "body": json.dumps(payload)
    }


def lambda_handler(event, context):
    try:
        url = _extract_url(event)
        result_dict = predict(url)

        return _response(200, result_dict)

    except ImageSourceUnavailable as exc:
        return _response(
            503,
            {"error": str(exc)}
        )

    except InvalidImageRequest as exc:
        return _response(
            400,
            {"error": str(exc)}
        )
