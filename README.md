# Decoding the Rhythms of Emotion: A Sentimental Journey Through Music Genres

Text Mining Group Project (2026/27) — **Group 20**

**Group Members**
- Lucas Casimiro — 20241796
- Lucas Christol — 20241827
- Miguel Gomes — 20241793
- Pedro Ferreira — 20241735

## Setup

```bash
pip install -r requirements.txt
```

## Project Structure & Execution Order

1. `notebooks/Group_20_nb01_introduction.ipynb` — Abstract, goals, literature context, and initial expectations.
2. `notebooks/Group_20_nb02_eda_and_preprocessing.ipynb` — EDA and dual text cleaning (`utils/pipeline.py`), generating `data/train_cleaned.pkl.gz` and `data/test_cleaned.pkl.gz`.
3. `notebooks/Group_20_nb03_genre_identification.ipynb` — Genre classification (`TF-IDF` + `SelectKBest(chi2, k=100,000)` + `LogisticRegression(C=2.0)` + OOF class multipliers), generating `data/Group20_Version11.csv`.
4. `notebooks/Group_20_nb04_sentiment_analysis.ipynb` — Multi-granularity VADER/TextBlob sentiment analysis, temporal trends, views correlations, and sentiment-only genre separation.
5. `notebooks/Group_20_nb05_conclusion.ipynb` — Summary of findings, comparison with expectations, limitations, future work, and self-study annex.

> **Run order:** Execute `02` first to generate the cleaned pickle files, then run `03` and `04` (with `03`'s slow multi-fit tuning sweeps commented out and their saved outputs preserved).

## Final Submission

- `data/Group20_Version11.csv`
