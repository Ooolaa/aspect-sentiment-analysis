import ast
import torch
import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm # Useful for progress tracking

# M-ABSA is a separate repo (github.com/swaggy66/M-ABSA); point MABSA_ROOT at your clone.
ROOT = Path(__file__).resolve().parents[2]
MABSA_ROOT = Path(os.environ.get("MABSA_ROOT", ROOT.parent / "M-ABSA-main"))


def extract_aspects_and_labels(line):
    """
    Yields one (text, aspect, label) triple per annotated aspect on the line.

    M-ABSA format: text####[['aspect', 'category', 'positive'], ...]
    This is aspect-level, so every aspect on a sentence is a separate sample -
    taking only the first one collapses multi-aspect sentences and inflates
    agreement with whichever aspect happened to be annotated first.
    """
    if "####" not in line:
        return []

    text, _, raw_labels = line.partition("####")
    text = text.strip()

    try:
        labels = ast.literal_eval(raw_labels.strip())
    except (ValueError, SyntaxError):
        return []

    return [
        (text, aspect, sentiment.lower())
        for aspect, _category, sentiment in labels
        if sentiment
    ]

def run_absa_accuracy_test(file_path):
    model_name = "yangheng/deberta-v3-base-absa-v1.1"
    
    print(f"Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    # Read the label order off the checkpoint rather than assuming it - the
    # index order is a property of the model config, not a constant.
    id2label = {i: name.lower() for i, name in model.config.id2label.items()}

    correct_predictions = 0
    total_valid_entries = 0

    print(f"Processing entire dataset: {file_path}")

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in tqdm(lines):
        for text, aspect, true_sentiment in extract_aspects_and_labels(line):
            if not text or not aspect:
                continue

            # This model is aspect-based: it scores the sentence *towards a
            # given aspect*, so the aspect goes in as the second segment.
            inputs = tokenizer(
                text, aspect, return_tensors="pt", truncation=True, max_length=512
            )

            with torch.no_grad():
                outputs = model(**inputs)
                prediction = torch.argmax(outputs.logits, dim=1).item()

            if id2label.get(prediction) == true_sentiment:
                correct_predictions += 1

            total_valid_entries += 1

    if total_valid_entries > 0:
        accuracy = (correct_predictions / total_valid_entries) * 100
        print(f"\n--- Results ---")
        print(f"Total Sentences Tested: {total_valid_entries}")
        print(f"Correct Predictions: {correct_predictions}")
        print(f"Average Accuracy: {accuracy:.2f}%")
    else:
        print("No valid data entries found to test.")

if __name__ == "__main__":
    run_absa_accuracy_test(MABSA_ROOT / "data/coursera/en/test.txt")