# Waste Classification with MobileNetV2

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/MobileNetV2-Transfer%20Learning-2f6fdb" alt="MobileNetV2">
  <img src="https://img.shields.io/badge/ONNX-Inference-005CED?logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/AWS-Lambda%20%7C%20ECR%20%7C%20API%20Gateway-FF9900?logo=amazonaws&logoColor=white" alt="AWS">
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

<p align="center">
  <a href="#2-dataset">📦 Dataset</a> •
  <a href="#6-evaluation-results">📊 Results</a> •
  <a href="#8-environment-setup">⚙️ Setup</a> •
  <a href="#14-aws-deployment-architecture">☁️ Deployment</a> •
  <a href="#18-calling-the-api-gateway-endpoint">🔌 API</a> •
  <a href="#21-troubleshooting">🛠️ Troubleshooting</a>
</p>

An end-to-end deep-learning project that classifies waste images into six material categories. The project covers dataset inspection, reproducible data splitting, transfer learning with MobileNetV2, class-imbalance experiments, model evaluation, ONNX inference, secure image downloading, containerization, and cloud deployment using AWS Lambda and API Gateway.

Developed as a **Machine Learning Zoomcamp 2026 Capstone Project**.

| Test Accuracy | Macro F1 | Weighted F1 | Correct Predictions |
|:---:|:---:|:---:|:---:|
| **86.32%** | **85.49%** | **86.31%** | **328 / 380** |

> [!TIP]
> **Recommended starting point:** Open [`waste_classification_clean.ipynb`](waste_classification_clean.ipynb). It is the structured and documented notebook for understanding and reproducing the project. The original [`waste_classification.ipynb`](waste_classification.ipynb) is retained to document the exploratory development process.
>
> Click any **▶** arrow below to expand the details.

---

## Contents

<details open>
<summary><b>🧠 Data and Model</b></summary>

1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Model Architecture](#3-model-architecture)
4. [Image Preprocessing](#4-image-preprocessing)
5. [Experiments and Model Selection](#5-experiments-and-model-selection)
6. [Evaluation Results](#6-evaluation-results)

</details>

<details>
<summary><b>💻 Code and Local Usage</b></summary>

7. [Repository Structure](#7-repository-structure)
8. [Environment Setup](#8-environment-setup)
9. [Running the Clean Notebook](#9-running-the-clean-notebook)
10. [Running the Original Notebook](#10-running-the-original-notebook)
11. [Training with train.py](#11-training-with-trainpy)
12. [Automated Tests](#12-automated-tests)
13. [ONNX Model](#13-onnx-model)

</details>

<details>
<summary><b>☁️ Deployment and Operations</b></summary>

14. [AWS Deployment Architecture](#14-aws-deployment-architecture)
15. [Building and Running Docker Locally](#15-building-and-running-docker-locally)
16. [Publishing to Amazon ECR](#16-publishing-to-amazon-ecr)
17. [Updating AWS Lambda](#17-updating-aws-lambda)
18. [Calling the API Gateway Endpoint](#18-calling-the-api-gateway-endpoint)
19. [Invoking Lambda Directly](#19-invoking-lambda-directly)
20. [Security and Request Validation](#20-security-and-request-validation)
21. [Troubleshooting](#21-troubleshooting)
22. [Limitations and Future Improvements](#22-limitations-and-future-improvements)
23. [Dataset References](#23-dataset-references)

</details>

---

## 1. Project Overview

The objective is to classify an image of a waste item into one of six categories. The project combines model development, model serving, and cloud deployment.

### Supported classes

| Class | Description |
|---|---|
| `cardboard` | Cardboard and packaging |
| `glass` | Glass items and containers |
| `metal` | Metal waste |
| `paper` | Paper products |
| `plastic` | Plastic items and containers |
| `trash` | General trash category represented in the dataset |

### Project workflow

```mermaid
flowchart TD
    A["TrashNet Dataset"] --> B["Data Inspection"]
    B --> C["Stratified Data Split"]
    C --> D["Shared Image Preprocessing"]
    D --> E["MobileNetV2 Transfer Learning"]
    E --> F["Training Experiments"]
    F --> G["Validation-Based Model Selection"]
    G --> H["Final Test Evaluation"]
    G --> I["PyTorch Checkpoint"]
    I --> J["ONNX Export"]
    J --> K["Docker Image"]
    K --> L["Amazon ECR"]
    L --> M["AWS Lambda"]
    M --> N["Amazon API Gateway"]
    N --> O["Client"]
```

### Main components

<details>
<summary><b>Show the six components</b></summary>

1. **Dataset and experimentation:** Explore TrashNet, inspect image quality, split the data, and experiment with different training strategies.
2. **Model development:** Use a pretrained MobileNetV2 feature extractor and train a custom classification head.
3. **Consistent preprocessing:** Use the same image transformation implementation in PyTorch and Lambda inference.
4. **Model serving:** Run the exported ONNX model with ONNX Runtime.
5. **Cloud deployment:** Package the inference service in a Docker image, publish it to Amazon ECR, and deploy it to AWS Lambda.
6. **API security:** Validate user-supplied image URLs and restrict unsafe network destinations.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 2. Dataset

### 2.1 Dataset source

This project uses the **TrashNet** dataset, which contains **2,527 images** across six classes. Links are listed in [Dataset References](#23-dataset-references).

### 2.2 Original class distribution

| Class | Images |
|---|---:|
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |
| **Total** | **2,527** |

```mermaid
pie showData title Class distribution
    "Paper" : 594
    "Glass" : 501
    "Plastic" : 482
    "Metal" : 410
    "Cardboard" : 403
    "Trash" : 137
```

> [!IMPORTANT]
> The `Trash` class is underrepresented compared with the other classes. Class imbalance was therefore considered during model development.

<details>
<summary><b>2.3 Dataset directory</b></summary>

After downloading and extracting the dataset, the directory should contain six class folders:

```text
dataset-resized/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

The folder names are important because `torchvision.datasets.ImageFolder` derives the class mapping from directory names. The expected class order is:

```python
["cardboard", "glass", "metal", "paper", "plastic", "trash"]
```

The dataset is not included in this repository. Download it separately and place it in the expected local directory.

</details>

<details>
<summary><b>2.4 Dataset split</b></summary>

The project uses a **stratified split** with `random_state=42`.

| Split | Images | Percentage |
|---|---:|---:|
| Training | 1,768 | 70% |
| Validation | 379 | 15% |
| Test | 380 | 15% |
| **Total** | **2,527** | **100%** |

The split is stratified to preserve class proportions across subsets. The test set is reserved for final evaluation and must not be used for hyperparameter tuning or model selection.

</details>

<details>
<summary><b>2.5 Class distribution after splitting</b></summary>

| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Cardboard | 282 | 61 | 60 | 403 |
| Glass | 350 | 75 | 76 | 501 |
| Metal | 287 | 61 | 62 | 410 |
| Paper | 416 | 89 | 89 | 594 |
| Plastic | 337 | 72 | 73 | 482 |
| Trash | 96 | 21 | 20 | 137 |
| **Total** | **1,768** | **379** | **380** | **2,527** |

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 3. Model Architecture

The project uses **MobileNetV2 pretrained on ImageNet** as a feature extractor. The pretrained feature extractor is frozen, while a custom classification head is trained for the six waste categories.

### 3.1 Architecture

```mermaid
flowchart TD
    A["Input image<br/>3 × 224 × 224"] --> B["MobileNetV2 feature extractor<br/>ImageNet pretrained, frozen"]
    B --> C["Adaptive average pooling"]
    C --> D["Flatten: 1280 features"]
    D --> E["Fully connected: 1280 → 100"]
    E --> F["ReLU"]
    F --> G["Dropout 0.2"]
    G --> H["Output layer: 100 → 6"]
    H --> I["Six class logits"]
    I --> J["Softmax at inference"]
    J --> K["Class probabilities"]
```

<details>
<summary><b>3.2 Training configuration</b></summary>

| Parameter | Value |
|---|---|
| Architecture | MobileNetV2 |
| Pretrained weights | ImageNet `IMAGENET1K_V1` |
| Feature extractor | Frozen |
| Input resolution | 224 × 224 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Hidden layer size | 100 |
| Activation | ReLU |
| Dropout | 0.2 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Number of classes | 6 |
| Random seed | 42 |

The model returns logits during training. Softmax is applied in the inference service to obtain class probabilities.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 4. Image Preprocessing

A shared preprocessing implementation is located in [`models/preprocessing.py`](models/preprocessing.py). It is used by:

- `train.py`
- `waste_classification_clean.ipynb`
- `waste_classification.ipynb`
- `models/lambda_function.py`

The purpose is to keep the model input consistent between training and production inference.

### 4.1 Processing pipeline

```mermaid
flowchart LR
    A["Convert to RGB"] --> B["Resize shorter side to 224<br/>keep aspect ratio"]
    B --> C["Centre on white<br/>square canvas"]
    C --> D["Resize to 224 × 224"]
    D --> E["float32"]
    E --> F["Scale to 0–1"]
    F --> G["ImageNet normalization"]
    G --> H["NHWC → NCHW"]
```

<details>
<summary><b>Step-by-step description</b></summary>

1. Convert the image to RGB.
2. Resize the shorter side to 224 pixels while preserving the aspect ratio.
3. Create a white square canvas and centre the resized image.
4. Resize the resulting square image to 224 × 224.
5. Convert pixel values to `float32`.
6. Scale pixel values to the range [0, 1].
7. Normalize using ImageNet mean and standard deviation.
8. Convert from NHWC to NCHW layout.

</details>

<details>
<summary><b>Normalization values and input shapes</b></summary>

```python
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
```

| Input | Shape | Type |
|---|---|---|
| Single image | `(3, 224, 224)` | `float32` |
| Batch | `(N, 3, 224, 224)` | `float32` |

</details>

<details>
<summary><b>4.2 Training and inference consistency</b></summary>

The Lambda service imports the same preprocessing function used during training:

```python
from preprocessing import preprocess_image
```

The preprocessing test compares the training tensor with the tensor passed to ONNX Runtime. This helps prevent inconsistencies between training-time and inference-time image transformations.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 5. Experiments and Model Selection

Several strategies were explored to handle class imbalance and improve model performance.

### Clean notebook experiment configurations

| Experiment | Training DataLoader | Loss |
|---|---|---|
| Baseline | Shuffle | Standard `CrossEntropyLoss` |
| Class Weights | Shuffle | Weighted `CrossEntropyLoss` |
| Weighted Sampler | `WeightedRandomSampler` | Standard `CrossEntropyLoss` |

Validation and test DataLoaders are shared and are not resampled.

<details>
<summary><b>5.1 Baseline</b></summary>

The baseline experiment uses a shuffled training DataLoader, standard cross-entropy loss, the pretrained MobileNetV2 feature extractor, and the same classification head configuration.

```python
nn.CrossEntropyLoss()
```

</details>

<details>
<summary><b>5.2 Class-weighted loss</b></summary>

Class weights are computed using **training labels only**:

$$w_c = \frac{N}{C \times n_c}$$

- $N$ is the number of training examples.
- $C$ is the number of classes.
- $n_c$ is the number of training examples belonging to class $c$.

```python
nn.CrossEntropyLoss(weight=class_weights)
```

This increases the contribution of minority-class errors to the loss.

</details>

<details>
<summary><b>5.3 Weighted random sampling</b></summary>

The weighted sampler assigns each training sample a weight inversely proportional to the number of examples in its class:

```python
sample_weight = 1.0 / class_count
```

The sampler draws examples with replacement to increase the representation of underrepresented classes. This experiment uses ordinary cross-entropy loss; it does not also apply class weights.

</details>

<details>
<summary><b>5.5 Validation-based selection</b></summary>

The clean notebook evaluates available checkpoints on Validation. The selection rule is:

1. Highest Validation Macro F1.
2. Validation Accuracy as a tie-breaker.

The test set is not used to select the model. When new experiments are trained, each experiment saves its best checkpoint according to Validation Accuracy. The available checkpoints are then compared using the rule above.

</details>

<details>
<summary><b>5.6 Existing checkpoints</b></summary>

The notebook looks for:

```text
models/
├── baseline_best.pth
├── class_weights_best.pth
└── experiments/
    └── weighted_sampler_best.pth
```

The baseline and class-weighted checkpoints are included in the repository. The weighted-sampler checkpoint is optional; if it does not exist, the notebook skips that experiment during checkpoint evaluation.

New training runs are saved in separate timestamped experiment directories rather than replacing the existing selected checkpoints.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 6. Evaluation Results

The latest reported held-out test results are:

| Metric | Result |
|---|---:|
| Accuracy | **86.32%** |
| Macro F1-score | **85.49%** |
| Weighted F1-score | **86.31%** |
| Correct predictions | **328 / 380** |

The clean notebook generates the detailed classification report and confusion matrix from the test predictions.

<details>
<summary><b>6.1 Metric explanations</b></summary>

- **Accuracy:** the proportion of all test images classified correctly.
- **Macro F1-score:** the F1-score is calculated separately for each class, then averaged equally across all six classes. This is useful when class sizes are unequal.
- **Weighted F1-score:** the F1-scores are averaged using the number of test examples in each class as weights.

Because the `Trash` class has fewer images, its per-class metrics should be interpreted carefully. The notebook provides per-class precision, recall, F1-score, and support.

The test set is kept separate from model selection and hyperparameter tuning.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 7. Repository Structure

<details>
<summary><b>📁 Show the directory tree</b></summary>

```text
waste-classification/
│
├── README.md
├── requirements.txt
├── train.py
│
├── waste_classification.ipynb
├── waste_classification_clean.ipynb
│
├── models/
│   ├── Dockerfile
│   ├── lambda_function.py
│   ├── preprocessing.py
│   ├── secure_download.py
│   ├── publish.sh
│   ├── test.py
│   ├── invoke.py
│   │
│   ├── test_preprocessing.py
│   ├── test_secure_download.py
│   ├── test_lambda_handler.py
│   │
│   ├── baseline_best.pth
│   ├── class_weights_best.pth
│   │
│   ├── waste_classifier_mobilenet_v2.onnx
│   └── waste_classifier_mobilenet_v2.onnx.data
│
└── results/                      # Generated training outputs; not committed
```

**Dataset location:** By default, the notebooks expect `dataset-resized/` to be located one directory above the repository root (`../dataset-resized/`). The dataset is local and is not committed to Git.

</details>

<details>
<summary><b>📄 7.1 File descriptions</b></summary>

| File | Description |
|---|---|
| `README.md` | Project documentation and execution guide. |
| `requirements.txt` | Core Python dependencies. |
| `train.py` | Standalone PyTorch training pipeline. |
| `waste_classification.ipynb` | Original exploratory notebook documenting the development workflow. |
| `waste_classification_clean.ipynb` | Structured and documented notebook recommended for review and reproduction. |
| `models/preprocessing.py` | Shared image preprocessing implementation. |
| `models/lambda_function.py` | AWS Lambda handler and ONNX inference. |
| `models/secure_download.py` | Validated image downloader with SSRF and resource protections. |
| `models/Dockerfile` | AWS Lambda container image definition. |
| `models/publish.sh` | Builds and publishes a tagged image to Amazon ECR. |
| `models/test.py` | Authenticated API Gateway test client. |
| `models/invoke.py` | Direct synchronous Lambda invocation using Boto3. |
| `models/test_preprocessing.py` | Tests image preprocessing and training/Lambda parity. |
| `models/test_secure_download.py` | Tests URL validation, network restrictions, redirects, and image limits. |
| `models/test_lambda_handler.py` | Tests Lambda event validation and HTTP responses. |
| `models/baseline_best.pth` | Baseline PyTorch checkpoint. |
| `models/class_weights_best.pth` | Class-weighted PyTorch checkpoint. |
| `models/waste_classifier_mobilenet_v2.onnx` | ONNX model graph. |
| `models/waste_classifier_mobilenet_v2.onnx.data` | External tensor weights required by the ONNX graph. |

</details>

<details>
<summary><b>🚫 Files intentionally excluded from Git</b></summary>

- Dataset images.
- Virtual environments.
- `.env` files and credentials.
- Generated training runs and logs.
- Temporary AWS response and metadata captures.
- Local backup folders.
- Temporary experiment checkpoints unless intentionally selected for publication.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 8. Environment Setup

### 8.1 Development environment

- Python 3.14.7
- PyTorch 2.14.1
- TorchVision 0.29.1
- CUDA 12.6 for local GPU training
- NumPy, scikit-learn, Pillow

The AWS Lambda image uses the AWS Lambda Python 3.13 base image and ONNX Runtime for CPU inference. The local training environment and the Lambda inference image use different dependency sets.

### 8.2 Create a virtual environment

Run these commands from the repository root and pick your shell:

<details>
<summary><b>Windows / Git Bash</b></summary>

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
```

</details>

<details>
<summary><b>Windows / PowerShell</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

</details>

### 8.3 Install PyTorch and TorchVision

For the CUDA 12.6 development configuration:

```bash
python -m pip install torch==2.14.1 torchvision==0.29.1 \
  --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only installation or another CUDA version, use the official PyTorch installation selector.

### 8.4 Install project requirements

```bash
python -m pip install -r requirements.txt
```

The root `requirements.txt` contains `numpy`, `scikit-learn`, and `Pillow`. PyTorch and TorchVision are installed separately to allow selection of the appropriate CUDA or CPU build.

### 8.5 Install notebook and utility packages

```bash
python -m pip install pandas matplotlib jupyter pytest requests boto3 onnxruntime
```

These packages support notebook execution, testing, API requests, direct Lambda invocation, and ONNX validation.

### 8.6 Dataset path

The clean notebook searches for the repository root and uses the dataset directory located next to the repository folder:

```text
<project-parent>/dataset-resized/
```

The standalone `train.py` supports the `WASTE_DATA_DIR` environment variable. For the current Windows project layout, run this from the repository root:

<details>
<summary><b>Git Bash</b></summary>

```bash
export WASTE_DATA_DIR="$(pwd)/../dataset-resized"
echo "$WASTE_DATA_DIR"
ls "$WASTE_DATA_DIR"
```

</details>

<details>
<summary><b>PowerShell</b></summary>

```powershell
$env:WASTE_DATA_DIR = (Resolve-Path ..\dataset-resized).Path
$env:WASTE_DATA_DIR
Get-ChildItem $env:WASTE_DATA_DIR
```

</details>

The path must directly contain the six class folders.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 9. Running the Clean Notebook

The recommended notebook is `waste_classification_clean.ipynb`. Launch Jupyter from the repository root and open it:

```bash
jupyter notebook
```

<details>
<summary><b>9.1 Notebook sections</b></summary>

1. Imports, project paths, configuration, and reproducibility.
2. Dataset loading and class-balance inspection.
3. Image quality and visual inspection.
4. Stratified train/validation/test split.
5. Shared preprocessing.
6. Independent datasets and DataLoaders.
7. MobileNetV2 model definition.
8. Training and evaluation utilities.
9. Optional training experiments.
10. Validation-only checkpoint comparison and model selection.
11. Final test evaluation.
12. Optional local image prediction.
13. ONNX and PyTorch parity check.
14. Reproducibility notes and run summary.

</details>

<details>
<summary><b>9.2 Default notebook settings</b></summary>

```python
RUN_TRAINING = False
RUN_FINAL_TEST = True
```

With these settings:

- Existing checkpoints are loaded.
- Available checkpoints are evaluated on Validation.
- The best available checkpoint is selected using Validation Macro F1 and then Accuracy.
- The selected model is evaluated on Test.
- No new training run is started.

</details>

<details>
<summary><b>9.3 Run the three experiments</b></summary>

To train all three strategies (Baseline, Class Weights, Weighted Sampler), change:

```python
RUN_TRAINING = True
```

New checkpoints and histories are saved under `models/experiments/`, separately from the existing checkpoint files. Training may take significantly longer than evaluation, depending on CPU/GPU hardware.

</details>

<details>
<summary><b>9.4 Recommended execution</b></summary>

1. Confirm that the dataset directory exists.
2. Confirm that the expected checkpoint files exist.
3. Keep `RUN_TRAINING = False` for evaluation-only execution.
4. Choose **Kernel → Restart Kernel and Run All Cells**.
5. Review the validation comparison and selected checkpoint.
6. Review the final test metrics and confusion matrix.
7. Review the ONNX parity result.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 10. Running the Original Notebook

`waste_classification.ipynb` is intentionally retained alongside the clean notebook.

| Notebook | Purpose |
|---|---|
| `waste_classification.ipynb` | Original exploratory notebook showing the iterative, hands-on development and experimentation process. |
| `waste_classification_clean.ipynb` | Structured and documented version for easier understanding, reproducibility, evaluation, and review. |

The clean notebook is the recommended starting point. The original provides additional context about the development process and intermediate experiments.

Keep the repository directory structure intact when running either notebook so that imports from `models.preprocessing` work correctly.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 11. Training with train.py

Run the standalone training script from the repository root:

```bash
python train.py
```

Before execution:

1. Activate the virtual environment.
2. Install PyTorch and the project dependencies.
3. Set `WASTE_DATA_DIR` if the dataset is not in the script's default location.
4. Make sure the dataset contains all six class folders.

For the current Git Bash layout:

```bash
export WASTE_DATA_DIR="$(pwd)/../dataset-resized"
python train.py
```

<details>
<summary><b>11.1 Training workflow</b></summary>

1. Sets reproducible random seeds.
2. Detects CUDA availability and selects the device.
3. Loads the dataset using `ImageFolder`.
4. Checks the expected class order.
5. Creates a stratified 70/15/15 split.
6. Computes class weights using training labels only.
7. Creates train, validation, and test DataLoaders.
8. Builds a MobileNetV2 model with a frozen feature extractor.
9. Trains the custom classification head.
10. Uses Adam and weighted cross-entropy loss.
11. Saves the checkpoint with the best Validation Accuracy.
12. Saves training history and run metadata.
13. Loads the best checkpoint and evaluates it on the test set.

The standalone script uses class-weighted loss. The clean notebook provides the additional baseline and weighted-sampler experiments.

</details>

<details>
<summary><b>11.2 Training output</b></summary>

Each run creates a separate timestamped directory:

```text
results/
└── training_runs/
    └── run_YYYYMMDD_HHMMSS/
        ├── best_model.pth
        ├── training_history.csv
        └── training_metadata.json
```

The script does not overwrite a previous training run.

</details>

> [!WARNING]
> `train.py` performs a test evaluation at the end of each run. Use Validation for experimentation and model decisions. Avoid repeatedly using Test results to tune the model.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 12. Automated Tests

Run the three test files from the `models/` directory:

```bash
cd models

python -m pytest \
  test_preprocessing.py \
  test_secure_download.py \
  test_lambda_handler.py \
  -v
```

<details>
<summary><b>12.1 Preprocessing tests</b> (test_preprocessing.py)</summary>

- Portrait, landscape, and square image dimensions.
- Output image size.
- Output tensor shape.
- `float32` data type.
- Exact equality between the PyTorch training tensor and the tensor passed to ONNX inference.
- Successful ONNX inference and six output probabilities.

The parity test uses the actual shared preprocessing implementation and ONNX model.

</details>

<details>
<summary><b>12.2 Secure download tests</b> (test_secure_download.py)</summary>

- Supported HTTP and HTTPS schemes.
- Rejection of unsupported URL schemes.
- URL syntax and credential validation.
- Private, local, loopback, link-local, and reserved IP rejection.
- Internal hostname rejection.
- Mixed public/private DNS rejection.
- Redirect destination validation.
- Redirect limit enforcement.
- Pinned IP connections for HTTP and HTTPS.
- TLS hostname verification.
- Maximum download size.
- Streaming body-size limit.
- Image dimensions and pixel-count limits.
- Supported image formats.
- Rejection of compressed HTTP response bodies.
- Classification of upstream HTTP 429 and 5xx responses as temporary failures.

</details>

<details>
<summary><b>12.3 Lambda handler tests</b> (test_lambda_handler.py)</summary>

- Missing image URL.
- Empty image URL.
- Non-string image URL.
- Invalid JSON body.
- Non-object request body.
- Missing URL inside API Gateway body.
- Unsafe URL error handling.
- Temporary upstream image-source failure.
- Successful classification response.

The test suite uses mocks for network and handler-specific cases where appropriate.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 13. ONNX Model

The inference service uses ONNX Runtime rather than loading the PyTorch model during each request.

```text
models/
├── waste_classifier_mobilenet_v2.onnx        # model graph
└── waste_classifier_mobilenet_v2.onnx.data   # external tensor weights
```

> [!IMPORTANT]
> Both files are required and must remain together.

<details>
<summary><b>13.1 ONNX Runtime session</b></summary>

The Lambda function creates the session using the CPU execution provider:

```python
session = ort.InferenceSession(
    MODEL_NAME,
    providers=["CPUExecutionProvider"]
)
```

The session is initialized in the Lambda execution environment and reused for subsequent warm invocations.

</details>

<details>
<summary><b>13.2 Inference pipeline</b></summary>

1. Downloads and validates the image.
2. Converts it to RGB.
3. Calls the shared preprocessing function.
4. Adds a batch dimension.
5. Passes the tensor to ONNX Runtime.
6. Applies softmax to the logits.
7. Returns probabilities for all six classes.

```python
image = download_image(url)
X = preprocess_image(image)[None, ...]
```

</details>

<details>
<summary><b>13.3 ONNX parity</b></summary>

The clean notebook includes a parity check between PyTorch and ONNX outputs. The current comparison uses `class_weights_best.pth` as its PyTorch reference. This comparison is valid only if the ONNX graph was exported from that same checkpoint.

If the ONNX model is exported from another checkpoint, update the reference checkpoint in the parity cell.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 14. AWS Deployment Architecture

The inference service is deployed using:

- **Amazon ECR** for the container image.
- **AWS Lambda** for model inference.
- **Amazon API Gateway** for the HTTP endpoint.
- **API key requirement** at API Gateway to identify API clients and apply usage-plan controls.

```mermaid
flowchart LR
    Client -->|"POST request + API key"| GW["API Gateway"]
    GW -->|"Lambda proxy integration"| V
    subgraph Lambda["AWS Lambda container"]
        V["Request validation"] --> D["Secure image download"]
        D --> P["Shared preprocessing"]
        P --> O["ONNX Runtime"]
        O --> S["Softmax probabilities"]
    end
    S -->|"JSON response"| Client
```

<details>
<summary><b>14.1 Current deployment configuration</b></summary>

| Setting | Value |
|---|---|
| AWS Region | `eu-north-1` |
| Lambda function | `waste-classification` |
| ECR repository | `waste-classification` |
| API Gateway stage | `test` |
| API resource | `/predict` |
| HTTP method | `POST` |
| Integration type | `AWS_PROXY` |
| API key requirement | Required |
| API key header | `x-api-key` |

Deployed endpoint:

```text
https://hcd3361756.execute-api.eu-north-1.amazonaws.com/test/predict
```

These identifiers describe the deployment used during project verification. They may change if AWS resources are recreated.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 15. Building and Running Docker Locally

The [`models/Dockerfile`](models/Dockerfile) uses the AWS Lambda Python 3.13 base image. It installs `onnxruntime` and `pillow`, and copies the ONNX graph, its external data, `preprocessing.py`, `secure_download.py`, and `lambda_function.py`.

### 15.1 Build the image

```bash
cd models

docker build \
  --platform linux/amd64 \
  --provenance=false \
  -t waste-classification:local \
  .
```

### 15.2 Run the container

```bash
docker run --rm -p 9000:8080 waste-classification:local
```

Keep this terminal running.

### 15.3 Invoke the local Lambda runtime

In another terminal:

```bash
curl -X POST \
  "http://localhost:9000/2015-03-31/functions/function/invocations" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/path/to/image.jpg"}'
```

Replace the example URL with a publicly accessible JPEG, PNG, or WebP image. This tests the Lambda container locally; it does not test API Gateway authentication or the production API key configuration.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 16. Publishing to Amazon ECR

The publishing script [`models/publish.sh`](models/publish.sh) performs these steps:

<details>
<summary><b>Show the publishing steps</b></summary>

1. Validates the Docker image tag.
2. Checks the required deployment files.
3. Verifies the AWS account identity.
4. Checks whether the image tag already exists.
5. Builds the image for `linux/amd64`.
6. Tags the local image.
7. Pushes it to Amazon ECR.
8. Verifies the published image metadata.

</details>

<details>
<summary><b>16.1 Prerequisites</b></summary>

- Docker Desktop is running.
- AWS CLI is installed.
- The AWS credentials are valid.
- The ECR repository exists.
- The active profile has ECR permissions.
- An ECR credential helper is installed and configured.
- All required model and deployment files are present in `models/`.

</details>

<details>
<summary><b>16.2 Current maintainer configuration</b></summary>

| Configuration | Current value |
|---|---|
| AWS profile | `ecr-helper-process` |
| AWS region | `eu-north-1` |
| AWS account | `403322446914` |
| ECR repository | `waste-classification` |

The script also includes a local Windows credential-helper path. Users deploying from another machine must update the AWS profile and credential-helper path to match their own setup.

Do not commit AWS credentials, API keys, secret keys, or session tokens.

</details>

### 16.3 Publish with a specific tag

```bash
cd models
bash publish.sh my-release-tag
```

Use a new unique tag. The script refuses to reuse an existing image tag.

### 16.4 Publish with an automatic tag

```bash
cd models
bash publish.sh
```

If no tag is provided, the script creates a UTC timestamp-based release tag. At the end, it prints the complete ECR image URI. Save that URI; it is required for the Lambda update step.

> [!NOTE]
> Pushing an image to ECR does not automatically update Lambda.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 17. Updating AWS Lambda

After publishing, update the function with the exact image URI printed by `publish.sh`, replacing `my-release-tag` with the actual tag:

```bash
IMAGE_URI="403322446914.dkr.ecr.eu-north-1.amazonaws.com/waste-classification:my-release-tag"

aws lambda update-function-code \
  --function-name waste-classification \
  --image-uri "$IMAGE_URI" \
  --region eu-north-1 \
  --profile ecr-helper-process
```

<details>
<summary><b>17.1 Verify the Lambda update</b></summary>

```bash
aws lambda get-function \
  --function-name waste-classification \
  --region eu-north-1 \
  --profile ecr-helper-process \
  --query '{State:Configuration.State,LastUpdateStatus:Configuration.LastUpdateStatus,ImageUri:Code.ImageUri}' \
  --output table
```

Confirm that:

- The function state is `Active`.
- The update status is `Successful`.
- The image URI matches the newly published image.

Only test the production endpoint after the Lambda update has completed. Keep the previous working image in ECR until the new release has been verified, so rollback is possible.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 18. Calling the API Gateway Endpoint

The deployed API accepts a JSON request containing a publicly accessible image URL. It does not accept a direct binary image upload.

### 18.1 Endpoint

```text
POST https://hcd3361756.execute-api.eu-north-1.amazonaws.com/test/predict
```

### 18.2 Required headers

```text
Content-Type: application/json
x-api-key: YOUR_API_KEY
```

> [!CAUTION]
> The API key is required by API Gateway. Never place a real API key in source code, notebooks, screenshots, or this README.

### 18.3 Request body

```json
{
  "url": "https://example.com/path/to/waste-image.jpg"
}
```

The image URL must point to a publicly accessible image supported by the downloader.

<details>
<summary><b>18.4 Git Bash / cURL example</b></summary>

```bash
export CHAPTER9_API_KEY="your-api-key"
API_URL="https://hcd3361756.execute-api.eu-north-1.amazonaws.com/test/predict"

curl -X POST "$API_URL" \
  -H "Content-Type: application/json" \
  -H "x-api-key: $CHAPTER9_API_KEY" \
  -d '{"url":"https://example.com/path/to/waste-image.jpg"}'
```

</details>

<details>
<summary><b>18.5 PowerShell example</b></summary>

```powershell
$env:CHAPTER9_API_KEY = "your-api-key"

$body = @{
    url = "https://example.com/path/to/waste-image.jpg"
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "https://hcd3361756.execute-api.eu-north-1.amazonaws.com/test/predict" `
    -Headers @{ "x-api-key" = $env:CHAPTER9_API_KEY } `
    -ContentType "application/json" `
    -Body $body
```

</details>

<details>
<summary><b>18.6 Example JSON response</b></summary>

The following values are illustrative only:

```json
{
  "cardboard": 0.001,
  "glass": 0.002,
  "metal": 0.003,
  "paper": 0.001,
  "plastic": 0.991,
  "trash": 0.002
}
```

The response contains a probability for each of the six classes. The class with the highest probability is the top prediction.

</details>

### 18.7 HTTP response codes

| HTTP status | Meaning |
|---|---|
| `200` | The image was accepted and classification completed. |
| `400` | The request, image, or destination was rejected as invalid or unsafe. |
| `403` | API Gateway rejected the request because the `x-api-key` header is missing or invalid. |
| `429` | API Gateway throttling or usage-plan quota limit was exceeded, if limits are configured. |
| `503` | The upstream image server returned HTTP 429 or an HTTP 5xx response. |

The API uses Lambda proxy integration so the handler's status code is returned through API Gateway. A missing or invalid API key is rejected by API Gateway before inference is performed.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 19. Invoking Lambda Directly

[`models/invoke.py`](models/invoke.py) invokes the Lambda function directly through Boto3. Configure AWS credentials with permission to invoke the function, then run:

```bash
python -m pip install boto3
cd models
python invoke.py
```

| Setting | Value |
|---|---|
| Lambda function | `waste-classification` |
| Region | `eu-north-1` |
| Invocation type | `RequestResponse` |

The sample image URL is defined inside `invoke.py`. Direct invocation requires AWS credentials and Lambda invoke permission; it does not use the API Gateway `x-api-key` header.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 20. Security and Request Validation

The API downloads images from user-supplied URLs, which is treated as an untrusted network operation. [`models/secure_download.py`](models/secure_download.py) applies multiple validation and resource restrictions.

```mermaid
flowchart TD
    A["User URL"] --> B{"URL valid?"}
    B -->|No| X["Reject: 400"]
    B -->|Yes| C{"All resolved IPs public?"}
    C -->|No| X
    C -->|Yes| D["Connect to validated IP"]
    D --> E{"Redirect?"}
    E -->|"Yes, max 3"| B
    E -->|No| F{"Upstream 429 or 5xx?"}
    F -->|Yes| Y["Temporary failure: 503"]
    F -->|No| G{"Size and image checks pass?"}
    G -->|No| X
    G -->|Yes| H["Run inference"]
```

<details>
<summary><b>20.1 URL validation</b></summary>

- Allows HTTP and HTTPS only.
- Allows standard HTTP port 80 and HTTPS port 443 only.
- Rejects malformed URLs.
- Rejects URLs containing username or password credentials.
- Rejects local and internal hostnames.
- Rejects encoded or scoped hostnames.
- Rejects private, loopback, link-local, multicast, reserved, and unspecified IP addresses.
- Requires hostnames to resolve to public IP addresses.
- Rejects DNS results containing a mixture of public and private destinations.

</details>

<details>
<summary><b>20.2 DNS and connection pinning</b></summary>

The downloader resolves the hostname and validates the returned IP addresses. It then connects to the previously validated numeric IP address rather than resolving the hostname again during connection establishment.

For HTTPS, it retains the original hostname for TLS hostname verification and certificate validation. This reduces exposure to DNS-rebinding attacks.

</details>

<details>
<summary><b>20.3 Redirect validation</b></summary>

- Redirects are handled manually.
- Maximum redirects: 3.
- Each redirect destination is validated again.
- Redirects to private or internal destinations are rejected before connecting to them.

</details>

<details>
<summary><b>20.4 Resource limits</b></summary>

| Limit | Value |
|---|---|
| Maximum URL length | 2,048 characters |
| Maximum download size | 10 MB |
| Maximum image width | 4,096 pixels |
| Maximum image height | 4,096 pixels |
| Maximum image pixels | 16,000,000 |
| Maximum redirects | 3 |
| Network timeout | 10 seconds |
| Accepted formats | JPEG, PNG, WebP |

The downloader also:

- Enforces the download limit while streaming response data.
- Rejects invalid `Content-Length` values.
- Rejects compressed HTTP response bodies other than identity encoding.
- Checks the actual decoded image format.
- Rejects animated images.
- Verifies and fully decodes the image before inference.

</details>

<details>
<summary><b>20.5 Error handling</b></summary>

| Exception | HTTP status |
|---|---|
| `InvalidImageRequest` | 400 |
| `ImageSourceUnavailable` | 503 |

Upstream HTTP 429 and HTTP 5xx responses are classified as temporary source failures and return HTTP 503. Other errors follow the exception classification implemented by the downloader. Not every DNS or socket-related failure is automatically classified as a temporary 503.

</details>

<details>
<summary><b>20.6 API key security</b></summary>

The API Gateway method requires an API key in the `x-api-key` header. The local API test script reads it from `CHAPTER9_API_KEY`.

Never commit API key values, AWS credentials, secret keys, or session tokens.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 21. Troubleshooting

Click the problem you are seeing.

<details>
<summary><b>❓ Dataset directory not found</b></summary>

Check the environment variable and list the directory. It should directly contain the six class folders.

```bash
# Git Bash
echo "$WASTE_DATA_DIR"
ls "$WASTE_DATA_DIR"
```

```powershell
# PowerShell
$env:WASTE_DATA_DIR
Get-ChildItem $env:WASTE_DATA_DIR
```

</details>

<details>
<summary><b>❓ Notebook cannot import models.preprocessing</b></summary>

Open Jupyter from the repository root and keep the folder structure intact:

```bash
cd /path/to/waste-classification
jupyter notebook
```

</details>

<details>
<summary><b>❓ ONNX Runtime cannot load the model</b></summary>

Check that both files exist. The external data file is required by the ONNX graph.

```text
models/waste_classifier_mobilenet_v2.onnx
models/waste_classifier_mobilenet_v2.onnx.data
```

</details>

<details>
<summary><b>❓ API returns 403 Forbidden</b></summary>

The API requires a valid API key. Check that:

- `CHAPTER9_API_KEY` is set.
- The value is correct.
- The key is enabled.
- The key is associated with the correct API usage plan and stage.
- The request includes the `x-api-key` header.

Do not share the API key in logs or screenshots.

</details>

<details>
<summary><b>❓ API returns 400 Bad Request</b></summary>

Check that the request body contains valid JSON:

```json
{ "url": "https://example.com/image.jpg" }
```

Also check that:

- The URL is HTTP or HTTPS.
- The destination is public.
- The image is JPEG, PNG, or WebP.
- The image is within the configured size limits.
- The URL does not redirect to a private or internal destination.

</details>

<details>
<summary><b>❓ API returns 503 Service Unavailable</b></summary>

The upstream image host may have returned HTTP 429 (rate limiting), 500, 502, 503, or 504. Try another stable, publicly accessible direct image URL.

A 503 indicates that the upstream image source was classified as temporarily unavailable. It is not a model prediction.

</details>

<details>
<summary><b>❓ Image host blocks requests</b></summary>

Some image hosts rate-limit automated requests, require cookies or browser headers, expire temporary URLs, or return an HTML page instead of an image file.

Use a stable direct URL to a publicly accessible JPEG, PNG, or WebP image.

</details>

<details>
<summary><b>❓ Docker image cannot be pushed</b></summary>

Check that:

- Docker Desktop is running.
- AWS CLI is installed.
- The configured AWS profile is valid.
- The profile has access to the expected AWS account.
- The ECR repository exists.
- The ECR credential helper is installed and available on `PATH`.
- The Docker image builds successfully before publishing.

</details>

<details>
<summary><b>❓ Lambda still uses the previous image</b></summary>

Pushing an image to ECR does not update Lambda automatically. Run the update command from [Section 17](#17-updating-aws-lambda) using the exact newly published image URI, then check:

```bash
aws lambda get-function \
  --function-name waste-classification \
  --region eu-north-1 \
  --profile ecr-helper-process
```

Confirm that the update status is successful and the image URI matches the new release.

</details>

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 22. Limitations and Future Improvements

| Area | Limitation or opportunity |
|---|---|
| Dataset size | TrashNet contains 2,527 images. A larger and more diverse dataset could improve generalization. |
| Class imbalance | `Trash` has fewer examples. Consider Macro F1 and per-class recall alongside accuracy. |
| Image URL input | The endpoint accepts a public image URL rather than a direct binary upload. |
| External image availability | Inference depends on the image host being reachable and permitting automated downloads. |
| Network error classification | Explicit upstream 429 and 5xx responses map to 503. Other network failures could be classified more precisely. |
| Model architecture | Fine-tune selected backbone layers or compare other lightweight architectures. |
| Generalization | TrashNet test performance does not guarantee the same performance in different environments. |
| Monitoring | Add structured metrics, request tracing, rate monitoring, and operational dashboards. |

<p align="right"><a href="#contents">⬆ Back to contents</a></p>

---

## 23. Dataset References

This project uses the TrashNet dataset created by **Gary Thung** and **Mindy Yang**.

- [Original TrashNet GitHub repository](https://github.com/garythung/trashnet)
- [TrashNet dataset on Hugging Face](https://huggingface.co/datasets/garythung/trashnet)
- [Original Stanford CS229 research report](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf)

Please consult the original dataset sources for applicable licensing and attribution requirements before redistributing the dataset.

<p align="right"><a href="#contents">⬆ Back to contents</a></p>
