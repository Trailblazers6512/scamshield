"""Generates scamshield-kaggle.ipynb. Run: python build_notebook.py"""
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})

md("""
# 🛡️ ScamShield: fine-tuned SMS scam and spam detector

**Pipeline:** refine a public SMS dataset → fine-tune `distilroberta-base` → evaluate → release the dataset and model on Hugging Face.

Setup on Kaggle:
1. **Settings → Accelerator → GPU T4 x2** (or P100), and **Internet → On**.
2. **Add-ons → Secrets**: add `HF_TOKEN` (a Hugging Face *write* token) and attach it to this notebook.
3. Set `HF_USER` below to your Hugging Face username, then **Run All** (~10 min).
""")

code("""
!pip install -q -U transformers datasets evaluate accelerate huggingface_hub scikit-learn
""")

code("""
HF_USER = "YOUR_HF_USERNAME"          # <-- change this
MODEL_REPO = f"{HF_USER}/scamshield-distilroberta"
DATA_REPO  = f"{HF_USER}/scamshield-sms-refined"
BASE_MODEL = "distilroberta-base"
SEED = 42

import os, re, numpy as np, pandas as pd, torch
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login
login(token=UserSecretsClient().get_secret("HF_TOKEN"))
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
""")

md("## 1. Build and refine the dataset")
code("""
from datasets import load_dataset, Dataset, DatasetDict
raw = load_dataset("ucirvine/sms_spam", split="train").to_pandas()
print("raw rows:", len(raw)); print(raw.label.value_counts())

def clean(t):
    t = re.sub(r"\\s+", " ", str(t)).strip()
    return t

df = raw.rename(columns={"sms": "text"})
df["text"] = df["text"].map(clean)
before = len(df)
df = df[df.text.str.len() > 2]
df = df.drop_duplicates(subset="text").reset_index(drop=True)   # remove exact duplicates (leak across splits)
print(f"removed {before-len(df)} duplicate/empty rows -> {len(df)}")

# Extra signal features, kept as metadata columns for analysis
df["has_url"]   = df.text.str.contains(r"(http|www\\.|\\.com|\\.co\\.uk)", case=False).astype(int)
df["has_phone"] = df.text.str.contains(r"\\d{5,}").astype(int)
df["has_money"] = df.text.str.contains(r"(£|\\$|₹|€|cash|prize|won|win)", case=False).astype(int)
df["length"]    = df.text.str.len()

from sklearn.model_selection import train_test_split
tr, tmp = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
va, te  = train_test_split(tmp, test_size=0.5, stratify=tmp.label, random_state=SEED)
ds = DatasetDict({k: Dataset.from_pandas(v.reset_index(drop=True)) for k, v in
                  {"train": tr, "validation": va, "test": te}.items()})
ds = ds.cast_column("label", load_dataset("ucirvine/sms_spam", split="train").features["label"])
print(ds)
print(df.groupby("label")[["has_url","has_phone","has_money","length"]].mean())
""")

code("""
ds.push_to_hub(DATA_REPO)
print("Dataset released:", f"https://huggingface.co/datasets/{DATA_REPO}")
""")

md("## 2. Baseline (TF-IDF + Logistic Regression) for comparison")
code("""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score
vec = TfidfVectorizer(ngram_range=(1,2), min_df=2)
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vec.fit_transform(tr.text), tr.label)
bp = lr.predict(vec.transform(te.text))
baseline = {"accuracy": accuracy_score(te.label, bp), "f1_spam": f1_score(te.label, bp)}
print("BASELINE", baseline)
""")

md("## 3. Fine-tune DistilRoBERTa")
code("""
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding, set_seed)
set_seed(SEED)
id2label = {0: "ham", 1: "spam"}; label2id = {v: k for k, v in id2label.items()}
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
tds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL, num_labels=2, id2label=id2label, label2id=label2id)

def metrics(p):
    preds = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, preds), "f1_spam": f1_score(p.label_ids, preds)}

args = TrainingArguments(
    output_dir="out", num_train_epochs=3, learning_rate=3e-5,
    per_device_train_batch_size=32, per_device_eval_batch_size=64,
    warmup_ratio=0.1, weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="f1_spam",
    fp16=torch.cuda.is_available(), report_to="none", seed=SEED, save_total_limit=1)
trainer = Trainer(model=model, args=args, train_dataset=tds["train"], eval_dataset=tds["validation"],
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()
""")

md("## 4. Evaluate on the held-out test set")
code("""
pred = trainer.predict(tds["test"])
yp = pred.predictions.argmax(-1)
print(classification_report(te.label, yp, target_names=["ham","spam"], digits=4))
final = {"accuracy": accuracy_score(te.label, yp), "f1_spam": f1_score(te.label, yp)}
print("BASELINE ", {k: round(v,4) for k,v in baseline.items()})
print("FINE-TUNED", {k: round(v,4) for k,v in final.items()})

from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
ConfusionMatrixDisplay.from_predictions(te.label, yp, display_labels=["ham","spam"], cmap="Blues")
plt.title("ScamShield: test confusion matrix"); plt.savefig("confusion_matrix.png", dpi=120); plt.show()
""")

code("""
from transformers import pipeline
clf = pipeline("text-classification", model=trainer.model, tokenizer=tok,
               device=0 if torch.cuda.is_available() else -1)
for s in ["URGENT! You have won a £1000 prize. Call 09061701461 now to claim.",
          "Hey, are we still meeting for lunch at 1?",
          "Your bank account is suspended. Verify at http://secure-bank-login.co now",
          "Mom said dinner is at 8, don't be late"]:
    print(clf(s)[0], "<-", s)
""")

md("## 5. Release the model on Hugging Face (with model card)")
code("""
card = f'''---
license: apache-2.0
language: en
base_model: {BASE_MODEL}
datasets: [{DATA_REPO}]
pipeline_tag: text-classification
tags: [spam-detection, scam-detection, sms, fraud, distilroberta]
metrics: [accuracy, f1]
---
# 🛡️ ScamShield: DistilRoBERTa SMS scam/spam detector

Fine-tuned `{BASE_MODEL}` that flags scam/spam SMS messages (`spam`) vs normal messages (`ham`).

## Results (held-out test set)
| Model | Accuracy | F1 (spam) |
|---|---|---|
| TF-IDF + LogReg baseline | {baseline["accuracy"]:.4f} | {baseline["f1_spam"]:.4f} |
| **ScamShield (this model)** | **{final["accuracy"]:.4f}** | **{final["f1_spam"]:.4f}** |

## Data
[`{DATA_REPO}`](https://huggingface.co/datasets/{DATA_REPO}): a refined version of UCI SMS Spam Collection:
whitespace-normalised, exact duplicates removed (prevents train/test leakage), stratified 80/10/10 split,
plus engineered signal columns (`has_url`, `has_phone`, `has_money`, `length`).

## Usage
```python
from transformers import pipeline
clf = pipeline("text-classification", model="{MODEL_REPO}")
clf("Congratulations! You won a free iPhone, click http://bit.ly/x to claim")
```

## Training
3 epochs, lr 3e-5, batch 32, max_len 128, fp16, best checkpoint by validation F1.

## Limitations
English SMS only; trained on older UK-centric messages, so new scam styles (UPI/OTP fraud, crypto) may be missed.
Use it as a warning signal, not as a final decision.
'''
open("README.md","w").write(card)
trainer.model.push_to_hub(MODEL_REPO); tok.push_to_hub(MODEL_REPO)
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj="README.md", path_in_repo="README.md", repo_id=MODEL_REPO)
api.upload_file(path_or_fileobj="confusion_matrix.png", path_in_repo="confusion_matrix.png", repo_id=MODEL_REPO)
print("Model released:", f"https://huggingface.co/{MODEL_REPO}")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("scamshield-kaggle.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote scamshield-kaggle.ipynb")
