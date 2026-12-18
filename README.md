# Waste Classification with Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Project-Completed-2ea44f?style=for-the-badge" alt="Project completed">
  <img src="https://img.shields.io/badge/PyTorch-Transfer%20Learning-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ONNX-Model%20Export-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/AWS-Lambda%20%7C%20ECR%20%7C%20API%20Gateway-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white" alt="AWS">
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker">
</p>

An end-to-end deep learning project that classifies waste images into six categories. The workflow covers dataset preparation, transfer learning with a pretrained MobileNetV2 model, experiments for improving generalization and handling class imbalance, final evaluation, ONNX export, and cloud inference using an AWS Lambda container image behind API Gateway.

This project was developed as part of the **Machine Learning Zoomcamp 2026 Capstone Project**.

<p align="center">
  <a href="#-results">Results</a> •
  <a href="#-model-and-training">Model & Training</a> •
  <a href="#-deployment">Deployment</a> •
  <a href="#-running-the-api-test">API Test</a> •
  <a href="#-repository-structure">Repository</a>
</p>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Results](#-results)
- [Dataset](#-dataset)
- [Model and Training](#-model-and-training)
- [Experiments](#-experiments)
- [Final Test Evaluation](#-final-test-evaluation)
- [Deployment](#-deployment)
  - [Deployment Architecture](#deployment-architecture)
  - [ONNX Model](#onnx-model)
  - [AWS Lambda Container](#aws-lambda-container)
  - [Amazon ECR Image Publishing](#amazon-ecr-image-publishing)
  - [API Gateway Request and Response](#api-gateway-request-and-response)
- [Running the API Test](#-running-the-api-test)
- [Invoking Lambda Directly](#-invoking-lambda-directly)
- [Running the Container Locally](#-running-the-container-locally)
- [Repository Structure](#-repository-structure)
- [Reproducing the Training](#-reproducing-the-training)
- [Limitations and Notes](#-limitations-and-notes)
- [Acknowledgements](#-acknowledgements)

---

## Project Overview

The goal is to build an image classifier that recognizes the material/category of a waste item. The model predicts one of the following six classes:

| Class | Description |
|---|---|
| Cardboard | Cardboard and packaging |
| Glass | Glass containers and items |
| Metal | Metal waste |
| Paper | Paper waste |
| Plastic | Plastic containers and items |
| Trash | General/non-recyclable trash category in the dataset |

The project has two main parts:

1. **Model development:** train and evaluate a PyTorch image classifier using transfer learning.
2. **Model serving:** export the selected model to ONNX and serve predictions through an AWS Lambda container image exposed by API Gateway.

The dataset and experimental checkpoints are not all committed. The repository contains the notebook, selected PyTorch checkpoints, ONNX model files, and deployment code.

## 🏆 Results

<div align="center">

| Test Metric | Result |
|---|---:|
| **Accuracy** | **87.11%** |
| **Macro F1-score** | **86.39%** |
| **Weighted F1-score** | **87.00%** |
| Correct predictions | 331 / 380 |

</div>

The selected model achieved **87.11% test accuracy** and **86.39% macro F1-score** on the held-out test set. Macro F1 is particularly useful here because it gives each class equal weight, including the underrepresented Trash class.

## 📦 Dataset

This project uses the **TrashNet Dataset**, originally collected by Gary Thung and Mindy Yang.

- **Dataset:** [TrashNet on Hugging Face](https://huggingface.co/datasets/garythung/trashnet)
- **Original repository:** [garythung/trashnet](https://github.com/garythung/trashnet)
- **Original research report:** [Classification of Trash for Recyclability Status – Stanford CS229](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf)

The dataset contains **2,527 images** across six classes. The original images were resized to 512 × 384 pixels.

### Dataset Split

| Split | Images | Share |
|---|---:|---:|
| Training | 1,768 | 70.0% |
| Validation | 379 | 15.0% |
| Test | 380 | 15.0% |
| **Total** | **2,527** | **100%** |

### Class Distribution

<details>
<summary><strong>Show the class distribution across the splits</strong></summary>

| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Cardboard | 282 | 61 | 60 | 403 |
| Glass | 350 | 75 | 76 | 501 |
| Metal | 287 | 61 | 62 | 410 |
| Paper | 416 | 89 | 89 | 594 |
| Plastic | 337 | 72 | 73 | 482 |
| Trash | 96 | 21 | 20 | 137 |
| **Total** | **1,768** | **379** | **380** | **2,527** |

The Trash class has substantially fewer examples than the other classes. This imbalance was considered during model development and evaluation.

</details>

> **Dataset availability:** The dataset is not included in this repository. Download it from the source above and place the extracted data in the local project directory as expected by the notebook. The dataset folder is excluded through .gitignore.

**Attribution:** Please cite the original TrashNet repository and research report when using the dataset. The Hugging Face dataset page currently displays an MIT license; check the source pages for the applicable dataset terms before redistribution.

## 🧠 Model and Training

### Model Architecture

The classifier uses **MobileNetV2 pretrained on ImageNet** as a feature extractor. The pretrained feature extraction layers are frozen, and a custom classification head is trained for the six waste categories.

The classification head is:

1. MobileNetV2 feature extractor — frozen
2. Adaptive Average Pooling
3. Fully connected layer — 1280 → 100
4. ReLU activation
5. Dropout — 0.2
6. Output layer — 100 → 6

### Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Backbone | MobileNetV2 |
| Pretrained weights | ImageNet |
| Feature extractor | Frozen |
| Optimizer | Adam |
| Learning rate selected | 0.001 |
| Hidden layer size | 100 |
| Dropout | 0.2 |
| Loss | Weighted Cross Entropy for selected model |
| Number of classes | 6 |
| Input size | 224 × 224 |

### Image Preprocessing

Training and inference preprocessing follow the same core image representation:

1. Read the image and convert it to RGB.
2. Resize while preserving the original aspect ratio.
3. Add white padding to create a square image.
4. Resize to 224 × 224 pixels.
5. Convert pixel values to floating-point tensors.
6. Normalize using ImageNet statistics.

ImageNet normalization:

- Mean: <code>[0.485, 0.456, 0.406]</code>
- Standard deviation: <code>[0.229, 0.224, 0.225]</code>

The serving implementation reproduces the preprocessing expected by the PyTorch model before passing the tensor to ONNX Runtime.

## 🔬 Experiments

Several experiments were performed to improve validation performance and generalization.

<details>
<summary><strong>1. Learning-rate tuning</strong></summary>

The following learning rates were evaluated:

- <code>0.0001</code>
- <code>0.001</code>
- <code>0.01</code>

A learning rate of **0.001** provided the best validation performance among the tested values.

</details>

<details>
<summary><strong>2. Hidden-layer size</strong></summary>

The following hidden-layer sizes were compared:

- <code>1000</code>
- <code>500</code>
- <code>100</code>

A hidden-layer size of **100** achieved the best validation accuracy among these experiments.

</details>

<details>
<summary><strong>3. Dropout tuning</strong></summary>

The following dropout rates were evaluated:

- <code>0.1</code>
- <code>0.2</code>
- <code>0.5</code>
- <code>0.7</code>

A dropout rate of **0.2** achieved the best validation accuracy.

</details>

<details>
<summary><strong>4. Data augmentation</strong></summary>

The following transformations were tested:

- Random rotation
- Random horizontal flip
- Color jitter

Data augmentation did not improve overall validation performance in these experiments, so it was not retained as the selected training configuration.

</details>

<details>
<summary><strong>5. Class-imbalance handling</strong></summary>

Because the Trash class has significantly fewer examples, two approaches were evaluated:

- **Class weights:** increase the contribution of minority-class errors to the training loss.
- **WeightedRandomSampler:** increase the probability of sampling examples from underrepresented classes.

Class weights provided the best validation Trash Recall among the tested approaches and were selected for the final model.

</details>

### Model Selection

The selected model uses MobileNetV2 with class weights. The checkpoint was selected using validation performance, with particular attention to the underrepresented Trash class.

Selected checkpoint: **models/class_weights_best.pth**

The repository also includes **models/baseline_best.pth** for comparison.

## 📊 Final Test Evaluation

The selected checkpoint was evaluated once on an independent test set containing 380 images. The test set was kept separate from hyperparameter selection.

### Overall Metrics

| Metric | Score |
|---|---:|
| Accuracy | **0.8711** |
| Macro F1-score | **0.8639** |
| Weighted F1-score | **0.8700** |

### Per-Class Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cardboard | 0.95 | 0.92 | **0.93** | 60 |
| Glass | 0.89 | 0.83 | 0.86 | 76 |
| Metal | 0.80 | 0.89 | 0.84 | 62 |
| Paper | 0.87 | 0.92 | 0.90 | 89 |
| Plastic | 0.86 | 0.84 | 0.85 | 73 |
| Trash | 0.88 | 0.75 | 0.81 | 20 |

### Evaluation Highlights

- Cardboard achieved the highest F1-score: **0.93**.
- Paper achieved a recall of **0.92**.
- Metal achieved a recall of **0.89**.
- Trash achieved a precision of **0.88** and recall of **0.75**.
- The macro F1-score was **0.8639**, measuring performance across all six classes without weighting by class frequency.

---

# 🚀 Deployment

The trained PyTorch checkpoint was exported to ONNX and packaged in a Docker image based on the AWS Lambda Python 3.13 base image. The Lambda function loads the ONNX model with ONNX Runtime and returns class probabilities. API Gateway exposes the function through an HTTP endpoint.

## Deployment Architecture

The inference flow is:

~~~mermaid
flowchart LR
    A["Client"] -->|"POST image URL"| B["Amazon API Gateway"]
    B --> C["AWS Lambda"]
    subgraph D["Lambda container image"]
      E["Download image"]
      F["Resize and normalize"]
      G["ONNX Runtime"]
      H["Softmax probabilities"]
      E --> F --> G --> H
    end
    C --> E
    H --> C
    C --> B
    B -->|"JSON response"| A
~~~

### Inference Steps

1. A client sends a POST request containing an image URL.
2. API Gateway forwards the request to the Lambda function.
3. The Lambda handler extracts the URL from the API Gateway request body (or from a direct Lambda event).
4. The image is downloaded and converted to RGB.
5. The image is resized with aspect-ratio preservation and white padding, then normalized using ImageNet statistics.
6. ONNX Runtime executes the model using the CPU execution provider.
7. Softmax converts the model logits into probabilities for the six classes.
8. Lambda returns the class-probability dictionary as JSON.

## ONNX Model

The selected PyTorch model is available in two ONNX files:

| File | Purpose |
|---|---|
| models/waste_classifier_mobilenet_v2.onnx | ONNX model graph |
| models/waste_classifier_mobilenet_v2.onnx.data | External tensor weights used by the ONNX graph |

**Important:** Keep both ONNX files in the same directory. The .onnx.data file contains external model weights and is required at inference time. The deployment Dockerfile copies both files into the Lambda image.

The ONNX model is loaded with ONNX Runtime:

~~~python
session = ort.InferenceSession(
    MODEL_NAME,
    providers=["CPUExecutionProvider"]
)
~~~

The model output contains logits. The Lambda function applies a numerically stable softmax and maps the probabilities to:

~~~python
classes = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]
~~~

## AWS Lambda Container

The deployment files are inside the models/ directory.

| File | Responsibility |
|---|---|
| Dockerfile | Builds the Lambda container image |
| lambda_function.py | Image preprocessing, ONNX inference, and Lambda handler |
| invoke.py | Invokes the deployed Lambda function directly using Boto3 |
| test.py | Sends an HTTP request to the API Gateway endpoint |
| publish.sh | Builds, tags, and pushes the image to Amazon ECR |

### Docker Image Configuration

The Dockerfile:

- Uses <code>public.ecr.aws/lambda/python:3.13</code> as its base image.
- Installs <code>onnxruntime</code> and <code>keras-image-helper==0.0.2</code>.
- Copies the ONNX graph and its external data file into the image.
- Copies the Lambda handler.
- Starts <code>lambda_function.lambda_handler</code>.

The ONNX Runtime session uses <code>CPUExecutionProvider</code>. The session is created when the Lambda execution environment initializes, allowing it to be reused across warm invocations.

### Image Preprocessing in Lambda

The serving function uses <code>keras-image-helper</code> to download and prepare the image. It overrides the image-download function to send a browser-style User-Agent header and uses a 10-second download timeout.

The resize function preserves the image aspect ratio, resizes the longer side to 224 pixels, and centers the result on a white 224 × 224 canvas. The resulting batch is converted to channel-first format and normalized with the same ImageNet mean and standard deviation used during training.

## Amazon ECR Image Publishing

The Docker image is published to the ECR repository named **waste-classification** in **eu-north-1**, using the **v1** image tag in the current publishing script.

The publishing script builds the image for <code>linux/amd64</code>, tags it with the ECR repository URI, and pushes it:

~~~bash
cd models
bash publish.sh
~~~

<details>
<summary><strong>Manual ECR publishing workflow</strong></summary>

The following is the general workflow. Replace the account ID and AWS profile with values from your own AWS setup.

~~~bash
AWS_REGION="eu-north-1"
AWS_ACCOUNT_ID="<your-aws-account-id>"
ECR_REPOSITORY="waste-classification"
IMAGE_TAG="v1"

ECR_URI="$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY"

aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin \
    "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"

docker build --platform linux/amd64 --provenance=false \
  -t waste-classification .

docker tag waste-classification:latest "$ECR_URI:$IMAGE_TAG"
docker push "$ECR_URI:$IMAGE_TAG"
~~~

The repository's current publish.sh is tailored to the author's local AWS profile and ECR credential-helper setup. Adjust those local settings before using the script on another machine. Do not commit AWS access keys, secret keys, session tokens, or other credentials.

After publishing a new image, make sure the Lambda function is configured to use the intended ECR image URI. Pushing an image to ECR does not, by itself, update the Lambda function to a new image digest.

</details>

## API Gateway Request and Response

The API accepts a JSON request containing an image URL.

**HTTP method:** <code>POST</code>  
**Current route path:** <code>/test/predict</code>  
**Request content type:** <code>application/json</code>

### Request body

~~~json
{
  "url": "https://example.com/path/to/waste-image.jpg"
}
~~~

Use a publicly accessible direct image URL. The current implementation downloads the image from the supplied URL; it does not accept an image file upload.

### cURL example

Set API_URL to the API Gateway invoke URL configured for your deployment. If API Gateway API-key authorization is enabled, provide the key in the x-api-key header.

~~~bash
API_URL="https://<api-id>.execute-api.<region>.amazonaws.com/test/predict"

curl -X POST "$API_URL" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $CHAPTER9_API_KEY" \
  -d '{"url":"https://example.com/path/to/waste-image.jpg"}'
~~~

If API-key authorization is not enabled for the deployed endpoint, omit the x-api-key header.

### Response format

The API returns a probability for each class:

~~~json
{
  "cardboard": "<probability>",
  "glass": "<probability>",
  "metal": "<probability>",
  "paper": "<probability>",
  "plastic": "<probability>",
  "trash": "<probability>"
}
~~~

The probabilities are calculated from the model logits using softmax. The class with the highest probability is the model's top prediction.

When invoking Lambda directly, the handler returns an API Gateway-compatible response object containing statusCode, headers, and a JSON-encoded body.

## 🧪 Running the API Test

The models/test.py script sends a POST request to the API Gateway endpoint currently configured in the file.

Install its HTTP client if needed:

~~~bash
python -m pip install requests
~~~

Run the test:

~~~bash
cd models
python test.py
~~~

The script prints the HTTP status code and response body.

If your API Gateway deployment requires an API key, set the environment variable before running the script.

**Git Bash:**

~~~bash
export CHAPTER9_API_KEY="your-api-key"
python test.py
~~~

**PowerShell:**

~~~powershell
$env:CHAPTER9_API_KEY = "your-api-key"
python test.py
~~~

The script reads CHAPTER9_API_KEY and adds it as the x-api-key request header when the variable is present. The API URL is currently set inside models/test.py; update that value when using a different API Gateway deployment.

## Invoking Lambda Directly

The models/invoke.py script invokes the Lambda function synchronously through Boto3. The current script is configured for:

- Lambda function: <code>waste-classification</code>
- AWS Region: <code>eu-north-1</code>
- Invocation type: <code>RequestResponse</code>

Install Boto3 if needed:

~~~bash
python -m pip install boto3
~~~

Configure AWS credentials with permission to invoke the Lambda function, then run:

~~~bash
cd models
python invoke.py
~~~

The script sends a sample image URL and prints the Lambda response. Update the function name, region, and sample URL in invoke.py if your deployment uses different values.

## Running the Container Locally

The Lambda container can be built and tested locally with Docker before publishing it to ECR.

~~~bash
cd models

docker build --platform linux/amd64 --provenance=false \
  -t waste-classification:local .

docker run --rm -p 9000:8080 waste-classification:local
~~~

In another terminal, invoke the local Lambda runtime:

~~~bash
curl -X POST \
  "http://localhost:9000/2015-03-31/functions/function/invocations" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/path/to/waste-image.jpg"}'
~~~

The local invocation sends a direct Lambda event. Replace the example image URL with a publicly accessible image URL.

---

## 📁 Repository Structure

```text
waste-classification/
│
├── models/
│   ├── Dockerfile
│   ├── baseline_best.pth
│   ├── class_weights_best.pth
│   ├── invoke.py
│   ├── lambda_function.py
│   ├── publish.sh
│   ├── test.py
│   ├── waste_classifier_mobilenet_v2.onnx
│   └── waste_classifier_mobilenet_v2.onnx.data
│
├── results/
│   └── training_runs/
├── train.py
├── requirements.txt
├── waste_classification.ipynb
├── .gitattributes
├── .gitignore
└── README.md
```

### Files and Artifacts

- **train.py** — standalone training script for the MobileNetV2 classifier.
- **requirements.txt** — training dependencies.
- **waste_classification.ipynb** — original notebook containing experiments and model development.
- **baseline_best.pth** — baseline PyTorch checkpoint.
- **class_weights_best.pth** — selected checkpoint trained using class weights.
- **ONNX files** — exported model graph and external tensor weights.
- **lambda_function.py** — AWS Lambda inference handler.
- **Dockerfile** — Lambda container configuration.
- **publish.sh** — ECR publishing script.
- **invoke.py** — direct Lambda invocation test.
- **test.py** — API Gateway HTTP test.
- **results/training_runs/** — generated training checkpoints, history, and metadata.

The dataset and experimental checkpoints are excluded from version control.

---

## ♻️ Reproducing the Training

The project provides two approaches:

- **Jupyter Notebook:** the original experiments and model development workflow.
- **train.py:** a standalone script for training the selected configuration.

### 1. Prepare the Dataset

Download and extract the TrashNet dataset.

Expected structure:

```text
dataset-resized/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

Default dataset location:

```text
~/Desktop/ML-Projects/dataset-resized
```

To use a different location in Git Bash:

```bash
export WASTE_DATA_DIR="/path/to/dataset-resized"
```

### 2. Install Dependencies

Install PyTorch and TorchVision separately according to your hardware.

Example for CUDA 12.6:

```bash
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

### 3. Run Training

From the repository root:

```bash
python train.py
```

The training script:

1. Loads the dataset using ImageFolder.
2. Creates stratified 70/15/15 splits using random state 42.
3. Calculates class weights from the training set only.
4. Loads pretrained MobileNetV2.
5. Freezes the pretrained feature extractor.
6. Trains the custom classification head using weighted cross-entropy.
7. Evaluates validation performance after every epoch.
8. Saves the checkpoint with the best validation accuracy.
9. Evaluates the selected checkpoint on the held-out test set.

### 4. Training Configuration

| Parameter | Value |
|---|---|
| Architecture | MobileNetV2 |
| Pretrained weights | ImageNet |
| Feature extractor | Frozen |
| Input size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Hidden layer | 100 |
| Dropout | 0.2 |
| Loss function | Weighted Cross Entropy |
| Epochs | 50 |
| Training split | 70% |
| Validation split | 15% |
| Test split | 15% |
| Random state | 42 |

Class weights are calculated dynamically using the training-set distribution. WeightedRandomSampler is not used in the selected configuration.

### 5. Training Outputs

Each run creates a separate timestamped directory:

```text
results/
└── training_runs/
    └── run_<timestamp>/
        ├── best_model.pth
        ├── training_history.csv
        └── training_metadata.json
```

- **best_model.pth** — checkpoint with the best validation accuracy.
- **training_history.csv** — training and validation metrics for each epoch.
- **training_metadata.json** — model configuration, class weights, dataset path, and validation results.

Existing selected checkpoints and ONNX deployment artifacts are not overwritten.

### Reproducibility Note

The standalone script implements the selected training configuration documented in this project. Exact checkpoint reproduction is not guaranteed because results may vary depending on software versions, hardware, and random operations.

The original notebook remains available as the record of the model development experiments.



## ⚠️ Limitations and Notes

- TrashNet is a relatively small dataset. Performance on images from different environments, lighting conditions, camera angles, or waste types may differ from the reported test results.
- The Trash category has fewer test examples than the other classes; its recall should be interpreted with that limited support in mind.
- The inference API currently accepts an image URL rather than a binary image upload.
- The image URL must be reachable from the Lambda execution environment. The Lambda downloader has a 10-second request timeout.
- The ONNX graph depends on its external .onnx.data file. Keep both artifacts together when copying or rebuilding the container.
- The serving container uses CPU inference through ONNX Runtime.
- Do not expose a public inference endpoint without considering authentication, rate limiting, request validation, and the risks of downloading arbitrary user-supplied URLs.
- AWS resources such as Lambda, API Gateway, and ECR may incur charges depending on usage and configuration. Review and remove resources that are no longer needed.

## 🛠️ Technologies Used

| Area | Technologies |
|---|---|
| Language | Python |
| Deep learning | PyTorch, TorchVision |
| Model architecture | MobileNetV2, Transfer Learning |
| Data and evaluation | NumPy, scikit-learn, Matplotlib, Pillow |
| Model portability | ONNX |
| Inference | ONNX Runtime, keras-image-helper |
| API and serving | AWS Lambda, API Gateway |
| Containerization | Docker |
| Container registry | Amazon ECR |
| Cloud invocation | Boto3 |
| Development | Jupyter Notebook, Git, GitHub |

## ✅ Project Status

- [x] Dataset preparation and train/validation/test split
- [x] Custom PyTorch dataset and data loading
- [x] MobileNetV2 transfer learning
- [x] Classification-head design
- [x] Learning-rate, hidden-layer, and dropout experiments
- [x] Data augmentation experiments
- [x] Class-imbalance experiments (class weights and WeightedRandomSampler)
- [x] Checkpoint selection and final test evaluation
- [x] ONNX model export and deployment artifacts
- [x] AWS Lambda container implementation
- [x] Docker image build and ECR publishing workflow
- [x] API Gateway request test
- [x] Direct Lambda invocation test

---

## 🙏 Acknowledgements

- **Gary Thung and Mindy Yang** for creating the TrashNet dataset.
- **DataTalksClub** for the Machine Learning Zoomcamp learning materials.
- **PyTorch** and **TorchVision** for the deep learning framework and pretrained model ecosystem.
- **ONNX** and **ONNX Runtime** for portable model inference.
- **Amazon Web Services** for the cloud deployment services used in this project.

## Author

**Mohammed Algherbawi**

Built as an end-to-end machine learning project while studying the ML Zoomcamp.

[GitHub Profile](https://github.com/mohammed-gh99) • [Project Repository](https://github.com/mohammed-gh99/waste-classification)
