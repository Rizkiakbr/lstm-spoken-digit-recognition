# Spoken Digit Recognition using LSTM

![Python](https://img.shields.io/badge/Python-3.10+-3776AB) ![Keras](https://img.shields.io/badge/Keras-LSTM-D00000) ![Dataset](https://img.shields.io/badge/Dataset-FSDD-2E7D32) ![Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.3%25-brightgreen)

Muhammad Rizki Akbar (2802456681)

Google Colab: https://colab.research.google.com/drive/1Sd6R_5o1n_C0Mh4f1_pMT2iPForx6QlX

## 1. Introduction

This project uses an LSTM to recognize a spoken digit (0–9) from a short audio clip. An RNN processes data step by step and keeps a hidden state as memory, so it is suitable for sequential data like audio. A plain RNN often has trouble remembering early information because of the vanishing gradient problem. The LSTM solves this with a cell state and gates (forget, input, output). To check this, a SimpleRNN with the same structure is also trained and compared with the LSTM.

## 2. Case Description

Voice-based systems often need to understand spoken numbers, for example a call center that asks the customer to say their account number or PIN, or voice dialing on a phone. The task here is to classify one audio clip into one of 10 digits.

Audio is a sequence of short sound frames, and some digits only sound different in later frames (for example "six" and "seven"). So the problem is set up as **many-to-one classification**: the LSTM reads all frames of the clip and predicts the digit from its last hidden state.

## 3. Data Description

Dataset: [Free Spoken Digit Dataset (FSDD)](https://github.com/Jakobovski/free-spoken-digit-dataset)

- 3,000 English recordings (.wav, 8 kHz) from 6 speakers
- 300 recordings per digit, so the classes are balanced
- clip length 0.14–2.28 seconds (average 0.44 s)

![data](images/data_overview.png)

Preprocessing:
- Each clip is converted into **MFCC** features (20 coefficients per 16 ms frame) and normalized.
- Each sequence is padded to 42 frames, and a Masking layer makes the model ignore the padding. The final input shape is `(3000, 42, 20)`.
- Split: recordings with index 0–4 are used as the test set (300 clips, as recommended by the dataset author). The rest is split into train (2,295) and validation (405).

## 4. Performance Analysis

Model: `Masking → LSTM(64) → LSTM(64) → Dropout(0.3) → Dense(64) → Dense(10, softmax)`, trained with Adam and cross-entropy loss, with early stopping.

| Model | Test Accuracy | Test Loss |
|---|---|---|
| **LSTM** | **97.3%** | **0.140** |
| SimpleRNN | 86.7% | 0.463 |

![training](images/training_curves.png)

![confusion matrix](images/confusion_matrix.png)

- The LSTM gets only 8 out of 300 test clips wrong. Digits 0, 1, 5 and 9 are all correct. Digit 8 has the lowest recall (27/30), and most mistakes are predicted as "7".
- The LSTM learns faster and more stably than the SimpleRNN. The SimpleRNN's validation curve goes up and down, and its accuracy is about 10% lower. This matches the theory: the LSTM keeps information from the beginning of the clip better than a plain RNN.
- Limitations: the dataset only has 6 speakers and clean recordings, so performance on new voices or noisy audio would probably be lower.

## 5. Coding

The full code is in `LSTM_Spoken_Digit_Recognition_Muhammad_Rizki_Akbar.ipynb` (run it in Google Colab with *Runtime → Run all*; the dataset is downloaded automatically).

Main steps:
1. Download the dataset with `git clone`
2. Extract MFCC with `librosa` and pad the sequences
3. Split into train / validation / test
4. Build and train the LSTM and SimpleRNN models
5. Evaluate with accuracy, classification report and confusion matrix

Model code:

```python
def build_model(cell="lstm"):
    RNN = layers.LSTM if cell == "lstm" else layers.SimpleRNN
    model = keras.Sequential([
        keras.Input(shape=(MAX_LEN, N_MFCC)),
        layers.Masking(mask_value=0.0),
        RNN(64, return_sequences=True),
        RNN(64),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
```

Libraries: TensorFlow/Keras, librosa, NumPy, pandas, scikit-learn, Matplotlib, Seaborn.
