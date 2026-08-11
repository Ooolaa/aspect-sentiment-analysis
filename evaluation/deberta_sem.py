import os
import torch
import xml.etree.ElementTree as ET
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]

# 1. Load Model and Tokenizer
# The top-level dir holds the *best* checkpoint (training used
# load_best_model_at_end), which is checkpoint-450, not the last one.
model_path = os.environ.get("MODEL_PATH", ROOT / "models/deberta-coursera-finetuned")

# Fix for the Mistral/DeBERTa tokenizer regex warning
tokenizer = AutoTokenizer.from_pretrained(model_path, fix_mistral_regex=True)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

# 2. Label Mapping
# Training used LabelEncoder, which sorts alphabetically:
#   conflict (0), negative (1), neutral (2), positive (3)
# Older checkpoints were saved before train_deberta wrote id2label into the
# config, so they come back as LABEL_0..LABEL_3 - fall back to that order.
FALLBACK_LABELS = ["conflict", "negative", "neutral", "positive"]
id2label = {i: name.lower() for i, name in model.config.id2label.items()}
if any(name.startswith("label_") for name in id2label.values()):
    id2label = dict(enumerate(FALLBACK_LABELS))

def get_sentiment(text, aspect):
    # Added max_length=128 to match your training configuration 
    # and resolve the "no maximum length" warning.
    inputs = tokenizer(
        text, 
        aspect, 
        return_tensors="pt", 
        truncation=True, 
        padding="max_length", 
        max_length=128
    )
    with torch.no_grad():
        outputs = model(**inputs)
    
    prediction = torch.argmax(outputs.logits, dim=-1).item()
    return id2label[prediction]

# 3. Parse XML and Predict
# SemEval-2014 Task 4 laptops data - see README for how to obtain it.
tree = ET.parse(ROOT / 'data/Laptops Train.xml')
root = tree.getroot()

y_true = []
y_pred = []

print(f"{'Aspect':<20} | {'True':<10} | {'Predicted':<10}")
print("-" * 45)

for sentence in root.findall('sentence'):
    text_node = sentence.find('text')
    if text_node is None or text_node.text is None:
        continue
    text = text_node.text
    
    aspect_terms = sentence.find('aspectTerms')
    if aspect_terms is not None:
        for aspect in aspect_terms.findall('aspectTerm'):
            term = aspect.get('term')
            true_polarity = aspect.get('polarity')
            
            # Predict
            prediction = get_sentiment(text, term)
            
            y_true.append(true_polarity)
            y_pred.append(prediction)
            
            print(f"{term[:20]:<20} | {true_polarity:<10} | {prediction:<10}")

# 4. Calculate Accuracy
if y_true:
    acc = accuracy_score(y_true, y_pred)
    print(f"\nFinal Accuracy on XML Data: {acc:.2%}")
else:
    print("No aspect terms found to evaluate.")