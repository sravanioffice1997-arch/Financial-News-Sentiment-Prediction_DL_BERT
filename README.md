# Financial Sentiment Analysis using Deep Learning and NLP

## Project Overview

This project performs **3-class financial sentiment classification** on financial news headlines and tweets using Deep Learning and Natural Language Processing (NLP).

The implemented models include:

- Simple RNN
- LSTM
- GRU
- BERT (bert-base-uncased)

The project also includes a **Streamlit web application** that predicts the sentiment of user-entered financial news headlines.

---

## Dataset

The dataset consists of financial news headlines labeled into three sentiment classes.

| Label | Sentiment |
|-------|-----------|
| 0 | Bearish |
| 1 | Bullish |
| 2 | Neutral |

Dataset Split:

- Training Samples: **9,543**
- Validation Samples: **2,388**

---

## Project Structure

```
Financial-News-Sentiment-Prediction_DL_BERT_Project
│
├── notebooks/src
│   ├── RNN_LSTM_GRU.ipynb
│   └── BERT_FineTuning.ipynb
│
├── bert_sentiment_model/streamlit
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── training_args.bin
│
├── app.py
├── requirements.txt
├── README.md
└── screenshots/document

## Model Performance

| Model | Accuracy | Macro F1 |
|--------|---------:|---------:|
| Simple RNN | 59.59% | 0.4782 |
| LSTM | 65.58% | 0.2640 |
| GRU | 78.48% | 0.7119 |
| **BERT** | **87.94%** | **0.8461** |

### Best Model

The fine-tuned **BERT** model achieved the highest performance with:

- Accuracy: **87.94%**
- Macro F1-score: **0.8461**

---

## Streamlit Application

The project includes a Streamlit web application that allows users to analyze the sentiment of financial news headlines.

### Features

- Enter a financial headline or tweet.
- Predict sentiment as:
  - Bearish 📉
  - Bullish 📈
  - Neutral 😐
- Display class probabilities using a bar chart.
- Display validation dataset class distribution.
- Compare model performance.


## Run the Streamlit App

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## Example Input

```
Tesla shares surge after reporting record quarterly earnings.
```

### Example Output

```
Predicted Sentiment:
Bullish 📈
```

The application also displays the probability for each sentiment class using a bar chart.

---

## Results

- GRU was the best-performing RNN-based model.
- BERT significantly outperformed all RNN models.
- The Streamlit application enables real-time financial sentiment prediction.
