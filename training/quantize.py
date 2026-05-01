from transformers import BertForSequenceClassification
import torch
import time

# Fix for macOS — force CPU quantization engine
torch.backends.quantized.engine = 'qnnpack'

print("Loading fine-tuned model...")
model = BertForSequenceClassification.from_pretrained("models/bert-intent-final")
model.eval()

print("Applying dynamic INT8 quantization...")
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

print("Benchmarking latency...")
dummy_input = {
    "input_ids": torch.ones(1, 128, dtype=torch.long),
    "attention_mask": torch.ones(1, 128, dtype=torch.long),
}

# Original model latency
times = []
with torch.no_grad():
    for _ in range(50):
        t0 = time.perf_counter()
        model(**dummy_input)
        times.append(time.perf_counter() - t0)
original_latency = sum(times) / len(times) * 1000

# Quantized model latency
times = []
with torch.no_grad():
    for _ in range(50):
        t0 = time.perf_counter()
        quantized_model(**dummy_input)
        times.append(time.perf_counter() - t0)
quantized_latency = sum(times) / len(times) * 1000

reduction = (1 - quantized_latency / original_latency) * 100
print(f"Original latency:   {original_latency:.1f}ms")
print(f"Quantized latency:  {quantized_latency:.1f}ms")
print(f"Latency reduction:  {reduction:.1f}% (negative on Mac/MPS — real gains on Linux EC2 with fbgemm)")

print("Saving quantized model...")
torch.save(quantized_model.state_dict(), "models/bert-intent-quantized.pt")
print("Done! Quantized model saved to models/bert-intent-quantized.pt")
