# Hate Speech Detection (NLP)

Classifies tweets into **Hate speech**, **Offensive** or **Neither**, trained on 24,783 tweets labelled by human annotators.

**Best model: Linear SVM on word + character TF-IDF features: 89.9% accuracy, 0.74 macro-F1.**

## Results

Test set: 4,957 tweets (a 20% stratified split, seed 42).

| Model | Accuracy | Macro-F1 | Hate-speech F1 |
|---|---|---|---|
| Complement Naive Bayes | 0.862 | 0.663 | 0.309 |
| Logistic Regression (class-balanced) | 0.884 | 0.736 | 0.416 |
| **Linear SVM (class-balanced)** | **0.899** | **0.741** | **0.417** |

Per-class results for the best model:

| Class | Precision | Recall | F1 | Test tweets |
|---|---|---|---|---|
| Hate speech | 0.451 | 0.388 | 0.417 | 286 |
| Offensive | 0.942 | 0.936 | 0.939 | 3,838 |
| Neither | 0.835 | 0.900 | 0.867 | 833 |

![Confusion matrix](results/confusion_matrix.png)

### What the numbers say

- **Accuracy alone is misleading.** 77% of the tweets are "Offensive", so a model that always guesses "Offensive" would get 77% accuracy. That's why I pick the model by **macro-F1**, which weighs all three classes equally.
- **Hate speech is the hard class.** Only 5.8% of tweets are hate speech, and about half of them get classified as "Offensive". Both classes use the same slurs and swear words, and what separates them is who is being targeted. Bag-of-words features can't fully capture that. The dataset's authors report the same difficulty.
- **Class weighting helps.** Weighting classes in inverse proportion to their size lifted hate-speech F1 from 0.31 (Naive Bayes) to about 0.42.

## How it works

1. **Cleaning** (`src/preprocess.py`): decode HTML entities, lower-case, and remove URLs, @mentions, "RT" and symbols. Stopwords are kept, because words like "you", "go" and "back" carry meaning in abusive text.
2. **Features**: word TF-IDF (1–2 grams) combined with character TF-IDF (2–5 grams). The character n-grams catch misspelt or censored words such as `f*ck`.
3. **Models**: three linear classifiers compared on the same split. The best one by macro-F1 is saved as a single scikit-learn pipeline, so cleaning, features and model always stay in sync.

## Run it

```bash
pip install -r requirements.txt
python src/train.py                       # about 15 seconds: trains, prints metrics, saves the model
python src/predict.py "you are amazing"   # classify text
python src/predict.py                     # interactive mode
```

## Project structure

```
data/labeled_data.csv     dataset (Davidson et al., 2017)
src/preprocess.py         tweet cleaning
src/train.py              training, model comparison, metrics, confusion matrix
src/predict.py            command-line prediction
results/                  metrics.json, model_comparison.csv, confusion_matrix.png
```

## Limitations and next steps

- Hate-speech recall is still only about 39%. A fine-tuned transformer such as BERT or a Twitter-specific model would likely do much better, because it reads context and not just word counts.
- The labels come from crowd workers and reflect US Twitter around 2017. Like the original authors, I'd expect some bias in what counts as "offensive", for example around dialect.
- The dataset is English-only.

## Dataset and credit

The data is from **T. Davidson, D. Warmsley, M. Macy and I. Weber, "Automated Hate Speech Detection and the Problem of Offensive Language", ICWSM 2017** ([repository](https://github.com/t-davidson/hate-speech-and-offensive-language), MIT License). The dataset contains offensive language by nature.

---
Built by **Kunasani Mandeep**, B.Tech CSE, SRM Institute of Science and Technology
