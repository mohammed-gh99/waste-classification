import os
import sys

import requests


API_URL = (
    "https://hcd3361756.execute-api.eu-north-1.amazonaws.com"
    "/test/predict"
)

IMAGE_URL = "https://i.postimg.cc/4drpRSZp/plastic14.jpg"


def main():
    api_key = os.getenv("CHAPTER9_API_KEY")

    if not api_key:
        raise SystemExit(
            "CHAPTER9_API_KEY is required. Set it in your environment "
            "before running this test."
        )

    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
    }

    payload = {"url": IMAGE_URL}

    print("Sending request to the Waste Classification API...")

    try:
        response = requests.post(
            API_URL,
            json=payload,
            headers=headers,
            timeout=(5, 25),
        )
    except requests.RequestException as exc:
        raise SystemExit(f"API request failed: {exc}") from exc

    print("HTTP Status:", response.status_code)
    print("Response:", response.text)

    return 0 if response.ok else 1


if __name__ == "__main__":
    sys.exit(main())
