%md

# 📄 Financial Document Classifier


A production-ready document classification system that classifies financial documents into 5 categories using both text and image pipelines. Built with DistilBERT, Vision Transformer (ViT), FastAPI, and Docker.

---

## 🎯 Problem Statement

Financial institutions process thousands of documents daily — passports, salary slips, bank statements, property deeds. Manual classification is slow and error-prone. This project builds an automated classifier that identifies document type from either text content or document images.

### Categories
| Label | Class |
|-------|-------|
| 0 | ID Proof |
| 1 | Income Proof |
| 2 | Property Doc |
| 3 | Bank Statement |
| 4 | Other |

---

## 🏗️ Architecture

```
Financial Document Classifier
│
├── Text Pipeline
│   ├── Baseline : TF-IDF + Logistic Regression
│   └── Model    : DistilBERT (fine-tuned)
│
├── Image Pipeline
│   ├── Baseline : HOG features + Logistic Regression
│   └── Model    : ViT base patch16-224 (fine-tuned)
│
├── Evaluation
│   ├── Confusion Matrix
│   └── Per-class Precision / Recall / F1
│
├── Latency Analysis
│   ├── Single sample inference time
│   └── Throughput (predictions/sec)
│
├── FastAPI
│   ├── POST /predict/text
│   └── POST /predict/image
│
└── Docker — runs end to end
```
---

## 📊 Results

### Text Pipeline

| Model | Accuracy | Macro F1 | Latency | Throughput |
|-------|----------|----------|---------|------------|
| TF-IDF + LogReg | 1.00 | 1.00 | 1.84ms | 368/sec |
| DistilBERT | 1.00 | 1.00 | 9.70ms | 46/sec |

### Image Pipeline

| Model | Accuracy | Macro F1 | Training Time |
|-------|----------|----------|---------------|
| HOG + LogReg | 0.98 | ~0.98 | ~5 sec |
| ViT | 0.975 | 0.9749 | 4 min 14 sec |

### Key Insights
- TF-IDF is **5x faster** than DistilBERT with same accuracy on clean synthetic data
- DistilBERT advantage appears on **noisy/real-world** documents - context and subword understanding
- HOG outperforms ViT on clean synthetic images - ViT advantage emerges on real scanned documents
- Both pipelines struggle with **Property Doc vs Income Proof** - similar visual and linguistic layout
- Latency measured on CPU - GPU reduces transformer latency by ~10-20x

---

## 🗂️ Dataset

Fully synthetic dataset generated programmatically:

- **600 text samples** — 120 per class, template-based with random variation
- **600 document images** — rendered from text using Pillow, 224x224 PNG
- No external dataset dependency — fully reproducible

---

## 🚀 Quickstart

### Prerequisites
- Docker installed

### Run the API

```bash
git clone https://github.com/akasharyz/financial-classifier
cd financial-classifier
docker build -t financial-classifier .
docker run -p 8000:8000 financial-classifier
```

### Open the Landing Page

Open `index.html` in your browser — interactive UI for text and image classification.

### API Docs
http://localhost:8000/docs


---

## 📡 API Reference

### POST /predict/text

```json
Request:
{
  "text": "Account number 1234567890. Opening balance 5,000.",
  "model": "distilbert"
}

Response:
{
  "label": 3,
  "class_name": "Bank Statement",
  "confidence": 0.9998,
  "model_used": "DistilBERT"
}
```

### POST /predict/image
```
multipart/form-data
file: <image file>
model: "vit" or "hog"

Response:
{
"label": 0,
"class_name": "ID Proof",
"confidence": 0.9500,
"model_used": "ViT"
}
```


---

## 📁 Project Structure
```
financial_classifier/
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── logreg_text.pkl
│   ├── logreg_image.pkl
│   ├── distilbert/
│   └── vit/
├── app.py
├── index.html
├── requirements.txt
├── Dockerfile
└── README.md
```
---

## 🔬 Latency Analysis

Inference latency measured over 100 runs with 10 warmup runs on CPU:

| Model | Mean Latency | Throughput |
|-------|-------------|------------|
| TF-IDF + LogReg | 1.84ms | 368 preds/sec |
| HOG + LogReg | 2.63ms | 80 preds/sec |
| DistilBERT | 9.70ms | 46 preds/sec |
| ViT | 2.05ms | 55 preds/sec |

> Note: Latency measured on CPU (Google Colab free tier). GPU inference would reduce transformer latency by ~10-20x.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Text model | DistilBERT (distilbert-base-uncased) |
| Image model | ViT (google/vit-base-patch16-224) |
| Text baseline | TF-IDF + Logistic Regression |
| Image baseline | HOG + Logistic Regression |
| API framework | FastAPI + Uvicorn |
| Containerization | Docker |
| Data generation | Python, Pillow |
| Training | HuggingFace Transformers, Trainer API |
| Evaluation | Numpy, scikit-learn, matplotlib |

---

## Screenshots
<img width="1280" height="718" alt="image" src="https://github.com/user-attachments/assets/115984a1-4efb-4118-b7e1-d508ba3dbc0e" />
<img width="1280" height="638" alt="image" src="https://github.com/user-attachments/assets/7298b564-fe6a-413e-bef4-9f728210293a" />

## 📝 Notes

- Models trained on synthetic data - performance on real financial documents will vary
- For production use: retrain on real labeled documents
- GPU deployment recommended for transformer models in high-throughput scenarios
