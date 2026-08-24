# clinical-text-classification-lstm-vs-transformer
Comparing LSTM vs fine-tuned DistilBERT for classifying clinical notes into medical specialties

# Clinical Text Classification: LSTM vs Fine-Tuned Transformer

Comparing a from-scratch LSTM against a fine-tuned DistilBERT model for 
classifying clinical transcription notes into medical specialties.

![F1 Comparison](f1_comparison.png)

## Problem Statement

Hospitals and clinics generate large volumes of unstructured clinical text — 
transcribed notes, reports, and summaries. Automatically routing or tagging 
these by medical specialty can save significant manual effort. This project 
builds and compares two deep learning approaches to this classification task, 
using real clinical transcription data.

## Why This Comparison

Recurrent networks (LSTMs) and pretrained Transformers represent two very 
different philosophies for handling sequential text:
- **LSTM**: learns language patterns and the task entirely from scratch, 
  using only the training data provided
- **Transformer (DistilBERT)**: starts with broad language understanding 
  from large-scale pretraining, then adapts (fine-tunes) to the specific task

This project tests how much that pretrained knowledge actually matters when 
the downstream dataset is small (~2,500 training examples) and imbalanced — 
a realistic constraint in many real-world/medical NLP applications.

## Dataset

- **Source**: [MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) 
  — ~5,000 publicly available medical transcription reports (CC0 license)
- **Filtered to** 9 medical specialties with sufficient sample sizes 
  (dropped document-type categories like "Discharge Summary" and specialties 
  with too few examples)
- **Final dataset**: 3,104 notes → 2,483 train / 621 test (stratified 80/20 split)

| Specialty | Samples |
|---|---|
| Surgery | 1,088 |
| Cardiovascular / Pulmonary | 371 |
| Orthopedic | 355 |
| Radiology | 273 |
| General Medicine | 259 |
| Gastroenterology | 224 |
| Neurology | 223 |
| Urology | 156 |
| Obstetrics / Gynecology | 155 |

Note the significant class imbalance (Surgery is ~7x larger than the 
smallest class) — this became a central challenge in model development.

## Methodology

### Preprocessing
- Lowercased text, removed special characters, normalized whitespace
- **LSTM path**: Keras `Tokenizer` (10,000-word vocabulary), sequences 
  padded/truncated to 600 tokens (based on the 75th percentile note length)
- **Transformer path**: DistilBERT's pretrained WordPiece tokenizer, 
  truncated to 512 tokens (BERT's architectural maximum)

### Model 1: LSTM (from scratch)



### Model 2: Fine-tuned DistilBERT
`distilbert-base-uncased` with a classification head, fully fine-tuned for 
3 epochs (learning rate 2e-5, batch size 8).

## The Debugging Journey (LSTM)

Getting the LSTM to train well was not a straight line, and the process 
revealed some real lessons about small-dataset training:

1. **Initial attempt** overfit badly — training accuracy reached 66% while 
   validation accuracy stayed flat around 23%.
2. **Overcorrecting** (smaller LSTM, recurrent dropout, stacked dropout 
   layers) caused underfitting and unstable, erratic validation accuracy.
3. **Isolating the cause**: removing `class_weight` entirely produced smooth, 
   healthy training — revealing that aggressive class weighting (up to 2.2x 
   for rare classes) was destabilizing training on this small dataset.
4. **Final approach**: capped class weights at 1.5x, balancing training 
   stability with fairer attention to minority classes.

This mattered beyond just training stability — early results with high 
overall accuracy were misleading. The model was achieving ~42% accuracy 
almost entirely by over-predicting the majority class (Surgery: 97% recall), 
while completely failing on 5 of 9 specialties (0% recall). This is a good 
reminder that **accuracy alone is not a reliable metric on imbalanced data.**

## Results

| Metric | LSTM (from scratch) | DistilBERT (fine-tuned) |
|---|---|---|
| Validation Accuracy | 38% | **52%** |
| Macro Avg Precision | 0.26 | **0.52** |
| Macro Avg Recall | 0.29 | **0.47** |
| Macro Avg F1 | 0.23 | **0.48** |
| Classes with 0% recall | 2 of 9 (Ob/Gyn, Urology) | 0 of 9 |


DistilBERT didn't just score higher overall — it learned to distinguish 
**all 9 specialties**, including ones with as few as 124 training examples, 
where the LSTM failed entirely.

![Confusion Matrices](confusion_matrices.png)

The confusion matrices make this especially clear: the LSTM shows a strong 
vertical stripe under "Surgery" (predicting it regardless of true label), 
while DistilBERT shows a much stronger, more consistent diagonal — evidence 
of genuine per-class learning rather than majority-class guessing.

## Key Takeaways

- **Pretrained knowledge matters most on small, imbalanced datasets.** 
  DistilBERT's head start on general language understanding let it adapt to 
  a 2,500-example dataset far better than an LSTM starting from zero.
- **Class weighting is not automatically safe.** Standard "balanced" class 
  weights caused real training instability here; capping the ratio was 
  necessary for reliable convergence.
- - **Overall accuracy can hide model failure — and a lower accuracy can mean 
  a better model.** The LSTM's best "accuracy" (42%) came from an unstable, 
  imbalanced version that ignored rare classes entirely. The final, more 
  balanced version scored lower on accuracy (38%) but higher on macro F1 
  (0.23 vs 0.13) — a more honest measure of real performance.
## Limitations & Future Improvements

- Notes longer than the max token limit (600 for LSTM, 512 for DistilBERT) 
  were truncated, potentially losing information in the longest ~25% of notes
- The three rarest specialties (Gastroenterology, Obstetrics/Gynecology, 
  Urology) remain the hardest to classify for both models — more training 
  data or targeted augmentation could help
- A domain-specific pretrained model (e.g., ClinicalBERT or BioBERT) may 
  outperform general-purpose DistilBERT on this task
- Attention weight visualization could further validate that the Transformer 
  is focusing on clinically relevant terms

## Tech Stack

Python, TensorFlow/Keras, PyTorch, HuggingFace Transformers, scikit-learn, 
pandas, Google Colab (GPU)

## Repository Contents

- `clinical_text_classification_lstm_vs_transformer.ipynb` — full notebook 
  (data prep, both models, training, evaluation)
- `confusion_matrices.png`, `f1_comparison.png` — result visualizations
- `requirements.txt` — dependencies

## Dataset Citation

MTSamples data scraped from mtsamples.com, compiled and released on Kaggle 
by Tara Boyle under CC0 Public Domain license.

