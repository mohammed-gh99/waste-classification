import json
import boto3

# AWS Lambda configuration for waste classification project
FUNCTION_NAME = "waste-classification"
REGION_NAME = "eu-north-1"

# Initialize boto3 lambda client
lambda_client = boto3.client('lambda', region_name=REGION_NAME)

# Payload containing the image URL to test
payload = {
    "url": "https://i.postimg.cc/4drpRSZp/plastic14.jpg"
}

print("Invoking AWS Lambda function...")

# Invoke the Lambda function synchronously
response = lambda_client.invoke(
    FunctionName=FUNCTION_NAME,
    InvocationType='RequestResponse',
    Payload=json.dumps(payload)
)

# Parse the response payload
response_payload = json.loads(response['Payload'].read().decode('utf-8'))

print("\n--- Classification Result from AWS Lambda ---")
print(json.dumps(response_payload, indent=2))