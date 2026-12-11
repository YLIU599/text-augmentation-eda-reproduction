# Reproducing EDA (Easy Data Augmentation) for Text Classification

A reproduction of **EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks** (Wei and Zou, EMNLP-IJCNLP 2019), plus an extension that asks whether the method still helps once a model uses pretrained representations. EDA here means the four text augmentations from the paper (synonym replacement, random insertion, random swap, random deletion), implemented in [`src/eda.py`](src/eda.py); it is not exploratory data analysis.

## Question

Does simple text augmentation still help when the model already uses pretrained representations?

## Experiment Design

### Reproduction

I reproduced the central low-resource claim on **GLUE SST-2** using CNN and RNN text classifiers.

- Dataset: GLUE SST-2 sentiment classification
- Models: CNN and RNN text classifiers
- Training fractions: 10% and 100% for the final reproduction table
- Comparison: training without EDA vs training with EDA
- Evaluation: accuracy and macro F1 across 5 random seeds

Reproduction result: EDA helps clearly in the low-resource setting, while the full-data effect is smaller and less stable.

| Model | Accuracy gain at 10% data | Accuracy gain at 100% data |
|---|---:|---:|
| CNN | +4.22 percentage points | +1.49 percentage points |
| RNN | +2.48 percentage points | -0.71 percentage points |

### Extension

I extended the paper by testing whether EDA still helps with pretrained DistilBERT representations.

- Dataset: GLUE SST-2 sentiment classification
- Models:
  - TF-IDF with Logistic Regression
  - DistilBERT embeddings with Logistic Regression
- Training fractions: 10%, 30%, 50%, 100%
- EDA setting: `num_aug = 1`, `alpha = 0.1`
- DistilBERT model: `distilbert-base-uncased`
- Evaluation: accuracy and macro F1 across 5 random seeds

Extension result: DistilBERT outperforms TF-IDF at every training fraction. EDA still gives positive gains, but the gains are small.

| Model | Main EDA result |
|---|---|
| TF-IDF | Largest accuracy gain is +0.87 percentage points at 30% data |
| DistilBERT | Accuracy gains are about +0.14 to +0.37 percentage points |

## Figures

![Accuracy by training fraction](outputs/plots/accuracy_curve.png)
![EDA accuracy gain by training fraction](outputs/plots/eda_gain_accuracy.png)

Macro F1: [curve](outputs/plots/macro_f1_curve.png), [EDA gain](outputs/plots/eda_gain_macro_f1.png).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run Experiments

Run CNN and RNN reproduction:

```powershell
python -m src.run_cnn_rnn_reproduction --fractions 0.1 1.0 --seeds 13 21 42 87 100 --device cuda --batch-size 128 --epochs 5 --patience 2 --resume
```

Run TF-IDF and DistilBERT extension:

```powershell
python -m src.run_experiments --models tfidf distilbert --fractions 0.1 0.3 0.5 1.0 --seeds 13 21 42 87 100 --num-aug 1 --batch-size 64 --device cuda --resume
```

Generate extension plots:

```powershell
python -m src.plot_results --results outputs/results.csv --output-dir outputs/plots
```

For CPU-only machines, replace `--device cuda` with `--device cpu` and reduce batch size if needed.

## Key Outputs

```text
outputs/cnn_rnn_results.csv
outputs/cnn_rnn_summary_table.csv
outputs/cnn_rnn_gain_table.csv
outputs/results.csv
outputs/summary_table.csv
outputs/eda_gain_accuracy.csv
outputs/eda_gain_macro_f1.csv
outputs/plots/accuracy_curve.png
outputs/plots/macro_f1_curve.png
outputs/plots/eda_gain_accuracy.png
outputs/plots/eda_gain_macro_f1.png
```

## Takeaway

EDA remains a useful low-cost augmentation method, especially for weaker models and lower-resource settings. However, its marginal benefit becomes small when using pretrained representations such as DistilBERT.

## Reference

Jason Wei and Kai Zou. *EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks.* EMNLP-IJCNLP 2019. The augmentation code in this repository is an independent implementation of the operations described in the paper; it uses WordNet (via NLTK) for synonyms.
