# SMS Spam Detection using a Recurrent Neural Network

A deep learning project that automatically classifies SMS messages as **Ham** (normal) or **Spam** (unwanted) using a SimpleRNN model built with TensorFlow and Keras.

---

## Dataset

The dataset used is the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) from Kaggle.

| Class | Count |
|-------|-------|
| Ham   | 4825  |
| Spam  | 747   |
| **Total** | **5572** |

> The dataset is imbalanced. Class weights were applied during training to fix this.

---

## Project Structure

```
sms-spam-detection/
│
├── spam.csv                  # Dataset
├── sms_spam_rnn.py           # Full project code
└── README.md                 # This file
```

---

## Pipeline

```
Raw SMS Text
    ↓ Text Cleaning         lowercase, remove special characters
    ↓ Tokenization          each word → unique number
    ↓ Padding               fixed length of 100
    ↓ Embedding Layer       each number → dense vector
    ↓ SimpleRNN Layer       reads words in order, keeps context
    ↓ Dense Layers          learns patterns
    ↓ Sigmoid Output        score between 0 and 1
    ↓ Threshold > 0.5       SPAM or HAM
```

---

## Model Architecture

```
Input
  ↓
Embedding   (vocab=5000, output_dim=64, input_length=100)
  ↓
SimpleRNN   (64 units)
  ↓
Dense       (32 units, ReLU)
  ↓
Dense       (1 unit, Sigmoid)
```

---

## Installation

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

---

## How to Run

1. Download the dataset from Kaggle and place `spam.csv` in the project folder
2. Open the notebook in Google Colab or Jupyter
3. Run all cells in order

---

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~97%   |
| Precision | ~95%   |
| Recall    | ~93%   |
| F1-score  | ~94%   |

> Results may vary slightly depending on random initialization.

---

## Test on New Messages

```python
new_sms = [
    "Congratulations! You have won a free iPhone. Click here.",
    "Are we still meeting tomorrow at 10 AM?",
    "URGENT! Your account has been suspended. Click here immediately.",
    "Don't forget to bring your notebook to class tomorrow."
]
```

Expected output:
```
SMS    : Congratulations! You have won a free iPhone. Click here.
Résultat: SPAM (score: 0.98)

SMS    : Are we still meeting tomorrow at 10 AM?
Résultat: HAM (score: 0.04)
```

---

## Key Concepts

**Tokenization** — converts each word into a unique number so the model can process text.

**Padding** — makes all SMS messages the same length by adding zeros or cutting extra words.

**Embedding** — transforms each word number into a vector of numbers that captures the meaning of the word.

**SimpleRNN** — reads words one by one in order and remembers previous context, unlike a Dense layer which ignores word order.

**Class Weights** — gives more importance to Spam during training to fix the imbalance between Ham and Spam.

---

## Technologies Used

- Python 3
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn

---

## Author

Abderrahim Nait Ali Mohamed — Data Science Student
