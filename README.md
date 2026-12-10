# Amazon ML Challenge 2025

## Overview

**Amazon ML Challenge 2025** is a Python machine-learning project that predicts product prices from catalog text and image metadata. The solution fine-tunes a DistilBERT sequence-classification model and optimizes predictions with a custom SMAPE loss function.

The project loads training and test data from CSV files, converts prices to log space for training, generates predictions for unseen products, and exports the results in the required `sample_id,price` submission format.

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Enabled-red)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)](https://huggingface.co/docs/transformers/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-green)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Split-purple)](https://scikit-learn.org/)

### Leaderboard

<!-- Replace docs/images/amazon-ml-challenge-leaderboard.png with the hackathon leaderboard screenshot. -->

![Amazon ML Challenge 2025 Leaderboard](docs/images/Amazon ML Challenge 2025 Final Rank.png)

### Examples of Capabilities

1. **Catalog Text Processing:** Normalizes product titles and descriptions for model input.
2. **Transformer-Based Price Prediction:** Fine-tunes `distilbert-base-uncased` for regression over log-transformed prices.
3. **Custom SMAPE Optimization:** Uses a differentiable SMAPE loss tailored to the challenge evaluation metric.
4. **Training and Validation:** Splits the training data and evaluates the model using validation SMAPE.
5. **Submission Generation:** Predicts prices for the final test set and exports `dataset/test_out.csv`.
6. **Image Download Utility:** Downloads product images from `image_link` values for future multimodal experiments.

---

## Core Architecture

The system uses a compact Python pipeline that separates data preparation, model training, prediction, metric calculation, and image utilities.

```mermaid
graph TD
    A[Training CSV] --> B[Catalog Text Preprocessing]
    B --> C[Log-Price Transformation]
    C --> D[Train and Validation Split]
    D --> E[PriceDataset]
    E --> F[DistilBERT Model]
    F --> G[Custom SMAPE Trainer]
    G --> H[Best Model Checkpoint]
    H --> I[Test Dataset Prediction]
    I --> J[Price Inverse Transformation]
    J --> K[test_out.csv]
    L[Test Image Links] --> M[Image Download Utility]
```

### 1. Data Layer

The project reads `dataset/train.csv`, `dataset/test.csv`, and sample CSV files with Pandas. Product information is stored primarily in `catalog_content`, with `image_link` available for optional image processing.

### 2. Text Preprocessing

Catalog text is converted to lowercase and passed through the DistilBERT tokenizer. Token sequences are padded or truncated to a maximum length of 128 tokens.

### 3. Model Training

The project fine-tunes `distilbert-base-uncased` with one output logit. Target prices are transformed with `log1p`, and predictions are converted back with `expm1`.

### 4. Evaluation

Validation uses custom SMAPE, where lower values indicate better predictions. The trainer saves the best-performing checkpoint and loads it for final inference.

### 5. Submission Output

The final test predictions are converted to positive floats and written to `dataset/test_out.csv` with `sample_id` and `price` columns.

---

## Technology Stack

| Component | Technology | Purpose |
| --- | --- | --- |
| **Language** | Python 3.10 | Main development and execution environment |
| **Data Processing** | Pandas, NumPy | CSV loading, transformation, and numerical operations |
| **Machine Learning** | PyTorch | Tensor operations and model execution |
| **NLP Model** | Hugging Face Transformers | DistilBERT tokenizer and sequence model |
| **Training Interface** | Hugging Face Trainer | Training loops, checkpoints, logging, and early stopping |
| **Validation Split** | Scikit-Learn | Reproducible train-validation partitioning |
| **Evaluation Metric** | Custom SMAPE | Challenge-specific model optimization and reporting |
| **Image Utility** | Requests, urllib, tqdm | Product image downloading and progress display |

---

## Project Structure

```text
Amazon-ML-Challenge-2025/
├── README.md
├── Code.py
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   ├── sample_test.csv
│   ├── sample_test_out.csv
│   └── test_out.csv
└── src/
    ├── example.ipynb
    └── utils.py
```

---

## Dataset

The challenge data includes catalog content and product image links:

- `sample_id`: Unique product identifier.
- `catalog_content`: Product title and descriptive text.
- `image_link`: URL for the product image.
- `price`: Product price in the training and sample-output datasets.

The training pipeline currently uses `catalog_content` as the model input. `image_link` is retained for future image or multimodal features.

---

## Requirements

- Python 3.10 or newer
- NVIDIA GPU with CUDA support recommended
- Internet access for the first Hugging Face model download
- Sufficient memory and disk space for training checkpoints

Core Python packages:

```text
pandas
numpy
torch
scikit-learn
transformers
tqdm
requests
```

---

## Installation

Clone the repository:

```powershell
git clone https://github.com/anikait-reddy15/Amazon-ML-Challenge-2025.git
cd Amazon-ML-Challenge-2025
```

Create and activate a virtual environment:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the required packages:

```powershell
pip install pandas numpy torch scikit-learn transformers tqdm requests
```

For a CUDA-enabled PyTorch installation, install the version that matches your NVIDIA driver and CUDA toolkit from the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

---

## Running the Application

Run the complete training and prediction pipeline from the repository root:

```powershell
python Code.py
```

The script performs the following operations:

1. Loads and preprocesses `dataset/train.csv`.
2. Splits 90 percent of the data for training and 10 percent for validation.
3. Fine-tunes DistilBERT for up to 50 epochs.
4. Loads the best validation checkpoint.
5. Generates predictions for `dataset/test.csv`.
6. Saves `dataset/test_out.csv`.

---

## Usage Workflow

```mermaid
sequenceDiagram
    participant Data as CSV Dataset
    participant Pipeline as Python Pipeline
    participant Model as DistilBERT
    participant Output as Submission File

    Data->>Pipeline: Load catalog content and prices
    Pipeline->>Pipeline: Clean text and apply log1p
    Pipeline->>Pipeline: Split train and validation data
    Pipeline->>Model: Create tokenized datasets
    Pipeline->>Model: Train with custom SMAPE loss
    Model-->>Pipeline: Return best checkpoint
    Pipeline->>Model: Predict test product prices
    Model-->>Pipeline: Return log-price predictions
    Pipeline->>Output: Convert with expm1 and export CSV
```

### Typical Actions

1. Place `train.csv` and `test.csv` inside the `dataset` directory.
2. Configure training arguments in `Code.py`.
3. Run the training pipeline.
4. Monitor validation SMAPE in the console and logs.
5. Use `dataset/test_out.csv` as the submission file.
6. Optionally download product images through `src/utils.py`.

---

## Running Image Utilities

From the repository root, the notebook can download test-set images:

```powershell
python -c "from src.utils import download_images; import pandas as pd; test = pd.read_csv('dataset/test.csv'); download_images(test['image_link'], 'images')"
```

The utility uses a multiprocessing pool and skips image paths that are already downloaded.

---

## Prediction Function

`Code.py` exposes `predictor(sample_id, catalog_content, image_link)`. It:

1. Lowercases the catalog text.
2. Tokenizes the text with a maximum length of 128.
3. Runs it through the best loaded checkpoint.
4. Inverts the log transformation.
5. Prevents negative prices by applying a zero minimum.

The `sample_id` and `image_link` parameters are currently retained for compatibility, while text remains the only model input.

---

## Design Goals

### 1. Evaluation Alignment

The custom training loss and validation metric both follow SMAPE conventions used to measure this challenge.

### 2. Text-Based Baseline

DistilBERT provides a strong transformer baseline using catalog text without requiring a custom feature-engineering pipeline.

### 3. Reproducibility

A fixed train-validation split and saved best checkpoint make experiments easier to reproduce and compare.

### 4. Submission Compatibility

The output pipeline selects only `sample_id` and `price`, matching the standard submission format.

---

## 30-Day Implementation Roadmap

### Week 1 — Establish the Text Baseline

- Finalize robust catalog-text cleaning.
- Validate train-validation splitting.
- Benchmark DistilBERT with custom SMAPE.
- Record baseline leaderboard performance.

### Week 2 — Improve Feature Representation

- Combine item names, descriptions, bullet points, and product attributes.
- Experiment with longer token sequences.
- Tune learning rates, batch sizes, and warmup ratios.
- Compare additional pretrained transformer models.

### Week 3 — Improve Price Modeling

- Test different target transformations.
- Evaluate tabular features extracted from catalog text.
- Explore ensembles of transformer and traditional ML models.
- Investigate image embeddings through multimodal features.

### Week 4 — Package and Improve Reliability

- Separate training, prediction, utilities, and metrics into reusable modules.
- Add reproducible requirements or environment configuration.
- Add model and submission validation scripts.
- Improve logging and checkpoint management.

---

## Future Opportunities

- **Multimodal Learning:** Combine catalog text with product images.
- **Feature Engineering:** Extract quantities, brands, pack sizes, units, and categories.
- **Model Ensembles:** Blend transformer, CatBoost, XGBoost, and tabular baselines.
- **Robust Cross-Validation:** Use grouped or stratified validation for stable scoring.
- **Error Analysis:** Inspect outliers and identify weak catalog-content patterns.
- **Inference API:** Package the trained model behind a local prediction service.