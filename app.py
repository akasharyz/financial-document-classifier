from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import torch
import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2gray
import io
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoImageProcessor,
    AutoModelForImageClassification,
)
from fastapi.middleware.cors import CORSMiddleware

# --- App ---

app = FastAPI(
    title="Financial Document Classifier",
    description="Classifies financial documents into 5 categories",
    version="1.0.0",
)



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"]
)

LABEL_MAP = {
    0: "ID Proof",
    1: "Income Proof",
    2: "Property Document",
    3: "Bank Statement",
    4: "Other",
}

# ── Load models at startup ───────────────────────────────────────────

print("Loading models...")

vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
clf_text = joblib.load("models/logreg_text.pkl")

tokenizer = AutoTokenizer.from_pretrained("models/distilbert")
distilbert = AutoModelForSequenceClassification.from_pretrained(
    "models/distilbert"
)
distilbert.eval()

clf_image = joblib.load("models/logreg_image.pkl")

image_processor = AutoImageProcessor.from_pretrained("models/vit")
vit = AutoModelForImageClassification.from_pretrained("models/vit")
vit.eval()

print("All models loaded.")


# ── Schemas ──────────────────────────────────────────────────────────

class TextRequest(BaseModel):
    text: str
    model: str = "distilbert"


class PredictionResponse(BaseModel):
    label: int
    class_name: str
    confidence: float
    model_used: str


# ── Helper functions ─────────────────────────────────────────────────

def predict_text_tfidf(text: str):
    vec = vectorizer.transform([text])
    pred = clf_text.predict(vec)[0]
    proba = clf_text.predict_proba(vec)[0]

    return int(pred), float(proba.max())


def predict_text_distilbert(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128,
    )
    inputs.pop("token_type_ids", None)
    with torch.no_grad():
        outputs = distilbert(**inputs)

    proba = torch.softmax(outputs.logits, dim=-1)[0]
    pred = torch.argmax(proba).item()

    return int(pred), float(proba.max())


def extract_hog_features(img_array):
    gray = rgb2gray(img_array)

    features = hog(
        gray,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )

    return features


def predict_image_hog(img_array):
    features = extract_hog_features(img_array)
    pred = clf_image.predict([features])[0]
    proba = clf_image.predict_proba([features])[0]

    return int(pred), float(proba.max())


def predict_image_vit(img):
    inputs = image_processor(img, return_tensors="pt")

    with torch.no_grad():
        outputs = vit(**inputs)

    proba = torch.softmax(outputs.logits, dim=-1)[0]
    pred = torch.argmax(proba).item()

    return int(pred), float(proba.max())


# ── Routes ───────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "message": "Financial Document Classifier API",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict/text", response_model=PredictionResponse)
def predict_text(request: TextRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty",
        )

    if request.model == "tfidf":
        pred, confidence = predict_text_tfidf(request.text)
        model_used = "TF-IDF + LogReg"

    elif request.model == "distilbert":
        pred, confidence = predict_text_distilbert(request.text)
        model_used = "DistilBERT"

    else:
        raise HTTPException(
            status_code=400,
            detail="model must be 'tfidf' or 'distilbert'",
        )

    return PredictionResponse(
        label=pred,
        class_name=LABEL_MAP[pred],
        confidence=round(confidence, 4),
        model_used=model_used,
    )


@app.post("/predict/image", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    model: str = "vit",
):

    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image",
        )

    contents = await file.read()

    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_array = np.array(img.resize((224, 224)))

    if model == "hog":
        pred, confidence = predict_image_hog(img_array)
        model_used = "HOG + LogReg"

    elif model == "vit":
        pred, confidence = predict_image_vit(img)
        model_used = "ViT"

    else:
        raise HTTPException(
            status_code=400,
            detail="model must be 'hog' or 'vit'",
        )

    return PredictionResponse(
        label=pred,
        class_name=LABEL_MAP[pred],
        confidence=round(confidence, 4),
        model_used=model_used,
    )