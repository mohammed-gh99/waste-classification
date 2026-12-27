import json
import os
import sys
import unittest

from pathlib import Path
from unittest.mock import patch

MODELS_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(MODELS_DIR))

os.environ["MODEL_NAME"] = str(
    MODELS_DIR / "waste_classifier_mobilenet_v2.onnx"
)

import lambda_function
from secure_download import ImageSourceUnavailable, InvalidImageRequest


class LambdaHandlerTests(unittest.TestCase):

    def assert_bad_request(self, event, expected_message):
        response = lambda_function.lambda_handler(event, None)

        self.assertEqual(response["statusCode"], 400)

        payload = json.loads(response["body"])

        self.assertIn("error", payload)
        self.assertIn(expected_message, payload["error"])

    def test_missing_url(self):
        self.assert_bad_request(
            {},
            "image URL"
        )

    def test_empty_url(self):
        self.assert_bad_request(
            {"url": ""},
            "image URL"
        )

    def test_non_string_url(self):
        self.assert_bad_request(
            {"url": 123},
            "image URL"
        )

    def test_invalid_json(self):
        self.assert_bad_request(
            {"body": "{invalid json"},
            "valid JSON"
        )

    def test_body_must_be_object(self):
        self.assert_bad_request(
            {"body": json.dumps(["image.jpg"])},
            "JSON object"
        )

    def test_missing_url_in_api_gateway_body(self):
        self.assert_bad_request(
            {"body": json.dumps({"other": "value"})},
            "image URL"
        )

    def test_unsafe_url_error_returns_400(self):
        with patch.object(
            lambda_function,
            "predict",
            side_effect=InvalidImageRequest(
                "Private IP addresses are not allowed."
            )
        ):
            response = lambda_function.lambda_handler(
                {"url": "http://127.0.0.1/image.jpg"},
                None
            )

        self.assertEqual(response["statusCode"], 400)

        payload = json.loads(response["body"])

        self.assertIn("Private IP", payload["error"])

    def test_temporary_image_source_failure_returns_503(self):
        with patch.object(
            lambda_function,
            "predict",
            side_effect=ImageSourceUnavailable(
                "The image server is temporarily unavailable (HTTP 429)."
            )
        ):
            response = lambda_function.lambda_handler(
                {
                    "body": json.dumps({
                        "url": "https://example.com/image.jpg"
                    })
                },
                None
            )

        self.assertEqual(response["statusCode"], 503)

        payload = json.loads(response["body"])
        self.assertIn("temporarily unavailable", payload["error"])

    def test_success_returns_200(self):
        expected = {
            "cardboard": 0.9,
            "glass": 0.02,
            "metal": 0.02,
            "paper": 0.02,
            "plastic": 0.02,
            "trash": 0.02,
        }

        with patch.object(
            lambda_function,
            "predict",
            return_value=expected
        ):
            response = lambda_function.lambda_handler(
                {
                    "body": json.dumps({
                        "url": "https://example.com/image.jpg"
                    })
                },
                None
            )

        self.assertEqual(response["statusCode"], 200)
        self.assertEqual(
            json.loads(response["body"]),
            expected
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
