# Aspect-Based Sentiment Analysis

[![Base model](https://img.shields.io/badge/%F0%9F%A4%97_base_model-deberta--v3--base--absa--v1.1-FFD21E)](https://huggingface.co/yangheng/deberta-v3-base-absa-v1.1)
[![Best dev F1](https://img.shields.io/badge/dev_macro--F1-0.660-success)](#results)
[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Fine-tuning and evaluating aspect-based sentiment analysis (ABSA) models, plus the
scrapers and annotation tooling used to build a think-tank article corpus.

The core experiment fine-tunes [`yangheng/deberta-v3-base-absa-v1.1`](https://huggingface.co/yangheng/deberta-v3-base-absa-v1.1)
on the `coursera/en` split of [M-ABSA](https://github.com/swaggy66/M-ABSA), then
evaluates the result against out-of-domain benchmarks (SemEval-2014 laptops,
ACL-14 Twitter) and a hand-annotated Foursquare review set.

## Results

Fine-tuned DeBERTa-v3-base-ABSA, M-ABSA `coursera/en`, 5 epochs, lr 2e-5, batch 8,
`max_length` 128, on Apple Silicon MPS. Metrics are on the **dev** split:

| Epoch | Step | Accuracy | F1 (macro) | Eval loss |
|------:|-----:|---------:|-----------:|----------:|
| 1 | 150 | 0.8763 | 0.5984 | 0.6381 |
| 2 | 300 | 0.8844 | 0.6190 | 0.5922 |
| **3** | **450** | **0.8871** | **0.6595** | **0.5799** |
| 4 | 600 | 0.8871 | 0.6511 | 0.6335 |
| 5 | 750 | 0.8844 | 0.6342 | 0.6403 |

Best checkpoint by `f1_macro` is **step 450** (epoch 3); later epochs overfit.
Training runs with `load_best_model_at_end=True`, so the saved top-level model
*is* checkpoint-450 — evaluation scripts should point at the model directory,
not at `checkpoint-750`.

The gap between accuracy (~0.89) and macro-F1 (~0.66) is the class imbalance:
`conflict` and `neutral` are rare in this split.

## Layout

```
src/                            fine-tuning and in-domain evaluation
  deberta_finetune.py             train on M-ABSA coursera/en
  deberta_finetune_testing.py     evaluate the checkpoint + classification report
evaluation/                     out-of-domain and cross-model evaluation
  deberta_sem.py                  SemEval-2014 laptops (XML)
  deberta_acl.py                  ACL-14 Twitter
  test_brat_deberta.py            BRAT-annotated Foursquare reviews, DeBERTa
  test_brat_setfit.py             ...same data, SetFit-ABSA
  test_brat_mt5.py                ...same data, M-ABSA's mT5 baseline
  test_mabsa.py                   DeBERTa vs SetFit head-to-head on M-ABSA
  baselines/                      off-the-shelf models, no fine-tuning
crawler/                        Selenium scrapers + CSV repair pipeline
  brookings_crawler.py            search-results crawl (Brookings)
  brookings_content.py            full-article fetch
  hudson_crawler.py               search-results + content crawl (Hudson)
  check_.py                       crawl verification pass
  data_restore.py                 repair truncated titles by merge key
  data_cleaning.py                deduplicate on (Title, URL)
  blank_counter.py                report records with empty Full Text
preprocessing/
  Hudson_prepro.py                CSV article -> sentence-per-line
  modify.py                       sentences -> M-ABSA `text#### []` format
  combine_docx.py                 merge .docx parts into one document
data/brat_format/               hand-annotated Foursquare reviews (BRAT)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Scripts resolve paths against the repo root, so they run from any working
directory. Three environment variables override the defaults:

| Variable | Default | Used by |
|---|---|---|
| `MABSA_ROOT` | `../M-ABSA-main` | training + M-ABSA evaluation |
| `MODEL_PATH` | `models/deberta-coursera-finetuned` | evaluation scripts |
| `ABSA_DATA_DIR` | `data/` | crawler + preprocessing |

## Data and weights

Not committed to this repo:

- **Model weights** (~11 GB across 5 checkpoints). Publish to the Hugging Face
  Hub and pull with `MODEL_PATH=<hf-repo-id>`.
- **M-ABSA** — clone [swaggy66/M-ABSA](https://github.com/swaggy66/M-ABSA) next
  to this repo, or set `MABSA_ROOT`.
- **SemEval-2014 Task 4** laptops XML — obtain from the task organisers and place
  at `data/Laptops Train.xml`.
- **ACL-14 Twitter** (Dong et al., 2014) — place at `data/acl_14.txt`.
- **Scraped Brookings/Hudson article text** — third-party copyrighted content;
  regenerate with the scrapers in `crawler/`.

`data/brat_format/` *is* committed: those annotations are original work.

## Running

```bash
# Train (writes to models/deberta-coursera-finetuned)
python src/deberta_finetune.py

# Evaluate on the M-ABSA test split
python src/deberta_finetune_testing.py

# Out-of-domain
python evaluation/deberta_sem.py
python evaluation/deberta_acl.py

# Foursquare BRAT annotations
python evaluation/test_brat_deberta.py
python evaluation/test_brat_setfit.py
```

`preprocessing/modify.py` rewrites its input **in place** and takes the target as
an argument: `python preprocessing/modify.py data/test_hu.txt`.

## Citing

GitHub's **Cite this repository** button gives a citation from
[`CITATION.cff`](CITATION.cff).

This repo supersedes [SeedSent](https://github.com/Ooolaa/SeedSent), an earlier
snapshot of the same code, now archived.

## Known limitations

- `preprocessing/Hudson_prepro.py` only processes the first article (`df.loc[0]`);
  it was written as a one-off.
- The crawlers use absolute XPaths tied to the sites' 2026 markup and will need
  re-derived selectors when those pages change.
- Macro-F1 is held down by rare `conflict`/`neutral` classes; class weighting or
  resampling is the obvious next experiment.
