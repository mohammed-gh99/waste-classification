# Waste Classification Using Deep Learning

## Project Overview

This project focuses on building an image classification model that identifies different types of waste using Deep Learning and Transfer Learning.

The objective is to classify waste images into six categories and explore how different training strategies can improve classification performance, particularly for underrepresented classes.

This project is being developed as part of the **ML Zoomcamp 2026 Capstone Project**.

## Dataset

This project uses the **TrashNet Dataset**, originally collected by Gary Thung and Mindy Yang.

- **Dataset Download:** [TrashNet on Hugging Face](https://huggingface.co/datasets/garythung/trashnet)
- **Original GitHub Repository:** [garythung/trashnet](https://github.com/garythung/trashnet)
- **Original Research Report:** [Classification of Trash for Recyclability Status – Stanford CS229](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf)

The dataset contains 2,527 images across six waste categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

The original images were resized to 512 × 384 pixels.

### Dataset Split

The dataset was divided into three subsets:

| Dataset | Number of Images |
|---|---:|
| Training | 1,768 |
| Validation | 379 |
| Test | 380 |
| **Total** | **2,527** |

### Class Distribution

| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Cardboard | 282 | 61 | 60 | 403 |
| Glass | 350 | 75 | 76 | 501 |
| Metal | 287 | 61 | 62 | 410 |
| Paper | 416 | 89 | 89 | 594 |
| Plastic | 337 | 72 | 73 | 482 |
| Trash | 96 | 21 | 20 | 137 |
| **Total** | **1,768** | **379** | **380** | **2,527** |

The dataset is not included in this repository. Users should download it from the linked source.

**Dataset Attribution:** Please cite the original TrashNet repository and research report when using this dataset. The Hugging Face dataset page currently displays an MIT license; refer to the source and dataset page for applicable usage and redistribution terms.

## Model Architecture

The project uses **MobileNetV2 pretrained on ImageNet** through Transfer Learning.

The pretrained feature extraction layers are frozen, while a custom classification head is trained for the six waste categories.

### Classification Head

1. MobileNetV2 Feature Extractor (Frozen)
2. Adaptive Average Pooling
3. Fully Connected Layer (1280 → 100)
4. ReLU Activation
5. Dropout (0.2)
6. Output Layer (100 → 6)

### Model Training Configuration

| Parameter | Value |
|---|---:|
| Architecture | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Hidden Layer Size | 100 |
| Dropout Rate | 0.2 |
| Loss Function | Weighted Cross Entropy |
| Number of Classes | 6 |

## Data Preprocessing

The images are preprocessed using TorchVision transforms:

- Resize while maintaining the original aspect ratio.
- White padding to obtain square images.
- Resize to 224 × 224 pixels.
- Convert images to tensors.
- Normalize using ImageNet mean and standard deviation.

ImageNet normalization values:

- Mean: `[0.485, 0.456, 0.406]`
- Standard Deviation: `[0.229, 0.224, 0.225]`

## Experiments

Several experiments were performed to investigate model performance and improve generalization.

### 1. Learning Rate Tuning

The following learning rates were evaluated:

- 0.0001
- 0.001
- 0.01

The learning rate of 0.001 provided the best validation performance among the tested values.

### 2. Hidden Layer Size

Three hidden layer sizes were compared:

- 1000
- 500
- 100

The hidden layer size of 100 achieved the best validation accuracy among these experiments.

### 3. Dropout Tuning

The following dropout rates were evaluated:

- 0.1
- 0.2
- 0.5
- 0.7

A dropout rate of 0.2 achieved the best validation accuracy.

### 4. Data Augmentation

The following transformations were tested:

- Random Rotation
- Random Horizontal Flip
- Color Jitter

Data augmentation did not improve the overall validation performance in this experiment.

### 5. Class Imbalance Handling

The dataset contains significantly fewer Trash images compared with other categories.

Two approaches were evaluated:

- **Class Weights:** Increased the contribution of minority-class errors to the training loss.
- **WeightedRandomSampler:** Increased the sampling probability of images belonging to underrepresented classes.

Class Weights provided the best validation Trash Recall among the tested approaches.

## Model Selection

The selected model uses MobileNetV2 with Class Weights.

Its checkpoint was selected based on validation performance, with particular attention to the minority Trash class.

Selected checkpoint:

`class_weights_best.pth`

## Final Test Evaluation

The selected model was evaluated on an independent test set containing 380 images.

### Overall Performance

| Metric | Score |
|---|---:|
| Test Accuracy | **87.11%** |
| Macro F1-Score | **86.39%** |
| Weighted F1-Score | **87%** |

The model correctly classified 331 out of 380 test images.

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Cardboard | 0.95 | 0.92 | 0.93 | 60 |
| Glass | 0.89 | 0.83 | 0.86 | 76 |
| Metal | 0.80 | 0.89 | 0.84 | 62 |
| Paper | 0.87 | 0.92 | 0.90 | 89 |
| Plastic | 0.86 | 0.84 | 0.85 | 73 |
| Trash | 0.88 | 0.75 | 0.81 | 20 |

### Key Findings

- Cardboard achieved the highest F1-score at 0.93.
- Paper achieved a recall of 0.92.
- Metal achieved a recall of 0.89.
- Trash achieved a precision of 0.88 and a recall of 0.75.
- The model achieved a macro F1-score of 0.8639 across all six classes.

The test set was reserved for final evaluation and was not used for hyperparameter selection.

## Repository Structure

```text
waste-classification/
│
├── models/
│   ├── baseline_best.pth
│   └── class_weights_best.pth
│
├── waste_classification.ipynb
│
├── README.md
│
└── .gitignore
```

## Technologies Used

- Python
- PyTorch
- TorchVision
- NumPy
- Scikit-learn
- Matplotlib
- Pillow
- Jupyter Notebook

## Current Project Status

### Completed

- Dataset preparation and splitting.
- Custom PyTorch Dataset implementation.
- Image preprocessing.
- MobileNetV2 Transfer Learning.
- Custom classification head.
- Model training and validation.
- Hyperparameter tuning.
- Data augmentation experiments.
- Class imbalance handling.
- Model checkpointing.
- Final test evaluation.

### Planned

- Production-ready prediction pipeline.
- Model inference using individual images.
- REST API development using FastAPI.
- Docker containerization.
- Model deployment.
- Additional deployment work using concepts learned in ML Zoomcamp Chapters 9 and 10.

## Author

Developed as part of the Machine Learning learning journey and ML Zoomcamp 2026 Capstone preparation.