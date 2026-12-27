import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MODELS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODELS_DIR.parent

sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(MODELS_DIR))

os.environ["MODEL_NAME"] = str(
    MODELS_DIR / "waste_classifier_mobilenet_v2.onnx"
)

from preprocessing import preprocess_image, resize_and_pad
from train import get_transforms
import lambda_function as service


def make_image(width, height):
    rng = np.random.default_rng(width + height)
    pixels = rng.integers(
        0, 256,
        size=(height, width, 3),
        dtype=np.uint8
    )
    return Image.fromarray(pixels)


def test_supported_dimensions():
    sizes = [
        (512, 384),
        (384, 512),
        (512, 512),
        (640, 360),
        (360, 640),
        (224, 112),
        (112, 224),
    ]

    for width, height in sizes:
        image = make_image(width, height)
        resized = resize_and_pad(image)
        tensor = preprocess_image(image)

        assert resized.size == (224, 224)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == np.float32

        print(f"PASS: {width}x{height}")


def test_training_matches_lambda():
    image = make_image(512, 384)

    # Actual training preprocessing.
    training_tensor = get_transforms()(image).numpy()

    original_session = service.session
    original_downloader = service.download_image
    captured = {}

    class CapturingSession:
        def run(self, output_names, inputs):
            captured["input"] = inputs[service.input_name].copy()
            return original_session.run(output_names, inputs)

    try:
        service.session = CapturingSession()
        service.download_image = lambda url: image.copy()

        predictions = service.predict("local-integration-test")

    finally:
        service.session = original_session
        service.download_image = original_downloader

    lambda_tensor = captured["input"]

    np.testing.assert_array_equal(
        training_tensor,
        lambda_tensor[0]
    )

    assert lambda_tensor.shape == (1, 3, 224, 224)
    assert lambda_tensor.dtype == np.float32
    assert len(predictions) == 6
    assert np.isclose(sum(predictions.values()), 1.0, atol=1e-5)

    print("PASS: Training and Lambda tensors are exactly identical.")
    print("PASS: ONNX inference returned six valid probabilities.")


def main():
    test_supported_dimensions()
    test_training_matches_lambda()
    print("\nALL PREPROCESSING TESTS PASSED.")


if __name__ == "__main__":
    main()
