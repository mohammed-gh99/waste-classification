import requests
import os

api_key = os.getenv("CHAPTER9_API_KEY")

headers = {}
if api_key:
    headers["x-api-key"] = api_key

#url = 'http://localhost:9000/2015-03-31/functions/function/invocations'
url = 'https://hcd3361756.execute-api.eu-north-1.amazonaws.com/test/predict'

payload = {
    "url": "https://i.postimg.cc/4drpRSZp/plastic14.jpg"
}

print("Sending request to cloud API...")

response = requests.post(
    url,
    json=payload,
    headers=headers
)

print("Status:", response.status_code)
print("Response:", response.text)