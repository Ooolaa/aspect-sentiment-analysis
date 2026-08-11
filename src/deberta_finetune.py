import os
import ast
import torch
import numpy as np
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

# 1. Configuration
# Paths resolve against the repo root so scripts run from any working directory.
# M-ABSA is a separate repo (github.com/swaggy66/M-ABSA); point MABSA_ROOT at your clone.
ROOT = Path(__file__).resolve().parents[1]
MABSA_ROOT = Path(os.environ.get("MABSA_ROOT", ROOT.parent / "M-ABSA-main"))

model_name = "yangheng/deberta-v3-base-absa-v1.1"
train_path = MABSA_ROOT / "data/coursera/en/train.txt"
dev_path = MABSA_ROOT / "data/coursera/en/dev.txt"
test_path = MABSA_ROOT / "data/coursera/en/test.txt"
output_dir = ROOT / "models/deberta-coursera-finetuned"
device = "mps" if torch.backends.mps.is_available() else "cpu"

# 2. Parse M-ABSA format to Classification format
def load_mabsa_data(file_path):
    features = []
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if '####' in line:
                parts = line.strip().split('####')
                text = parts[0]
                try:
                    labels = ast.literal_eval(parts[1])
                    for aspect, category, sentiment in labels:
                        features.append({
                            "text": text,
                            "aspect": aspect,
                            "label": sentiment.lower()
                        })
                except Exception as e:
                    continue
    return features

# 3. Data Preparation
train_raw = load_mabsa_data(train_path)
dev_raw = load_mabsa_data(dev_path)
test_raw = load_mabsa_data(test_path)

tokenizer = AutoTokenizer.from_pretrained(model_name)

# Automatically detect all labels in both sets to avoid "unseen label" errors
all_sentiment_labels = sorted(list(set([d['label'] for d in train_raw] + [d['label'] for d in dev_raw])))
# num_labels = len(all_sentiment_labels)
label_encoder = LabelEncoder()
label_encoder.fit(all_sentiment_labels)
num_labels = len(label_encoder.classes_)
print(f"Detected Labels: {label_encoder.classes_}")

def preprocess_function(examples):
    # This prepares the Sentence [SEP] Aspect pair for DeBERTa
    return tokenizer(examples["text"], examples["aspect"], 
                     truncation=True, padding="max_length", max_length=128)

def prepare_dataset(raw_data):
    ds = Dataset.from_list(raw_data)
    # Convert labels to integers using the encoder
    ds = ds.map(lambda x: {"labels": int(label_encoder.transform([x["label"]])[0])}, remove_columns=["label"])
    return ds.map(preprocess_function, batched=True)

train_dataset = prepare_dataset(train_raw)
eval_dataset = prepare_dataset(dev_raw)
test_dataset = prepare_dataset(test_raw)

# 4. Metrics function for evaluation
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average='macro')
    }

# 5. Initialize Model
# Write the label names into the config so the saved checkpoint is
# self-describing - otherwise it serialises as LABEL_0..LABEL_3 and every
# downstream script has to re-derive the LabelEncoder's alphabetical order.
id2label = {i: str(name) for i, name in enumerate(label_encoder.classes_)}
label2id = {name: i for i, name in id2label.items()}

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)

# 6. Training Arguments
training_args = TrainingArguments(
    output_dir=str(output_dir),
    eval_strategy="epoch",            # renamed from evaluation_strategy in transformers 4.46
    save_strategy="epoch",            
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=5,               
    weight_decay=0.01,
    load_best_model_at_end=True,      
    metric_for_best_model="f1_macro",
    push_to_hub=False,
    # use_mps_device is also deprecated in favor of auto-detection or 'device'
    logging_steps=10,
    report_to="none"                  # Prevents errors if wandb is not installed
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,        
    tokenizer=tokenizer,
    compute_metrics=compute_metrics    
)

# 7. Run Training
print("\n--- Starting Fine-tuning ---")
trainer.train()

# 8. Evaluate the best checkpoint on the held-out test split
print("\n--- Final Test Results ---")
test_results = trainer.evaluate(test_dataset)
print(test_results)

# 9. Save final best model (load_best_model_at_end already restored it)
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"\nTraining complete. Best model saved to {output_dir}")