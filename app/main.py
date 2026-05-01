from fastapi import FastAPI
from pydantic import BaseModel
from transformers import BertForSequenceClassification, BertTokenizer
import torch
import random
import time
import json

app = FastAPI(title="Intent Classification API")

print("Loading tokenizer...")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

print("Loading models...")
model_v1 = BertForSequenceClassification.from_pretrained("models/bert-intent-final")
model_v1.eval()

model_v2 = BertForSequenceClassification.from_pretrained("models/bert-intent-v2-final")
model_v2.eval()

# Load label mappings from v2 model
with open("models/bert-intent-v2-final/config.json") as f:
    config = json.load(f)
id2label = config["id2label"]

class PredictRequest(BaseModel):
    text: str
    model_version: str = None

class PredictResponse(BaseModel):
    text: str
    intent: str
    confidence: float
    model_version: str
    latency_ms: float

def run_inference(text, model):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True
    )
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(**inputs).logits
    latency = (time.perf_counter() - t0) * 1000
    probs = torch.softmax(logits, dim=-1)
    confidence, idx = probs.max(dim=-1)
    intent = id2label[str(idx.item())]
    return intent, round(confidence.item(), 4), round(latency, 2)

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    version = req.model_version or random.choice(["v1", "v2"])
    model = model_v1 if version == "v1" else model_v2
    intent, confidence, latency = run_inference(req.text, model)
    return PredictResponse(
        text=req.text,
        intent=intent,
        confidence=confidence,
        model_version=version,
        latency_ms=latency
    )

@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": ["v1", "v2"]}

@app.get("/")
async def root():
    return {"message": "Intent Classification API", "docs": "/docs"}
