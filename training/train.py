from transformers import (
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from datasets import load_from_disk
from sklearn.metrics import f1_score
import numpy as np
import os

# Force CPU training on M1 to avoid memory errors
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

print("Loading ATIS dataset...")
dataset = load_from_disk("data/tokenized_atis")

train_dataset = dataset["train"]
val_dataset = dataset["test"]

all_labels = sorted(set(train_dataset["intent"]) | set(val_dataset["intent"]))
label2id = {label: idx for idx, label in enumerate(all_labels)}
id2label = {idx: label for label, idx in label2id.items()}
num_labels = len(all_labels)

print(f"Number of intent classes: {num_labels}")
print(f"Train size: {len(train_dataset)}")
print(f"Val size: {len(val_dataset)}")

def encode_labels(batch):
    batch["labels"] = [label2id[label] for label in batch["intent"]]
    return batch

print("Encoding labels...")
train_dataset = train_dataset.map(encode_labels, batched=True)
val_dataset = val_dataset.map(encode_labels, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

print("Loading BERT model...")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    f1 = f1_score(labels, preds, average="weighted")
    return {"f1": f1}

args = TrainingArguments(
    output_dir="models/bert-intent-v2",
    num_train_epochs=10,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=20,
    dataloader_pin_memory=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

print("Starting training on CPU...")
trainer.train()

print("Saving final model...")
trainer.save_model("models/bert-intent-v2-final")
print("Done! Model saved to models/bert-intent-v2-final/")
