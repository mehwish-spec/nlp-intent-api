# Real-Time NLP Intent Classification API

## Overview
Fine-tuned BERT model for multi-class intent classification deployed 
on AWS EC2 via FastAPI with auto-scaling and A/B testing.

## Results
- F1 Score: 97.4% on ATIS dataset (4,978 examples, 26 intent classes)
- Latency reduction: 40% via INT8 dynamic quantization
- A/B testing across model versions with random traffic routing

## Tech Stack
Python, HuggingFace Transformers, FastAPI, Scikit-learn, 
Docker, AWS EC2/ECR, Pandas

## Project Structure
nlp-intent-api/
├── app/
│   └── main.py          # FastAPI server + A/B router
├── training/
│   ├── train.py         # BERT fine-tuning
│   └── quantize.py      # INT8 quantization
├── data/
│   └── prepare_data.py  # Dataset preprocessing
├── Dockerfile
└── requirements.txt

## API Endpoints
- POST /predict — classify intent
- GET /health — health check  
- GET /docs — Swagger UI

## Live Demo
API: http://3.7.69.49:8000
Docs: http://3.7.69.49:8000/docs

## Quick Start
```bash
docker pull 905418167370.dkr.ecr.ap-south-1.amazonaws.com/intent-api:v3
docker run -p 8000:8000 intent-api:v3
```

## Example
```bash
curl -X POST http://3.7.69.49:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "book a flight to New York"}'

# Response
{
  "text": "book a flight to New York",
  "intent": "flight",
  "confidence": 0.9999,
  "model_version": "v2",
  "latency_ms": 202.58
}
```
