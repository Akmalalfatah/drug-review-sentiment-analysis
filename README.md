# Drug Review Sentiment Analysis: Algorithmic Benchmarks & Performance Evaluation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1A0FG3Ae4JjmYzFgM5SPnSx-U4enzuqrJ?usp=sharing)

An experimental Natural Language Processing (NLP) framework evaluating three distinct deep learning architectures to predict patient sentiment using a dataset of 53,766 medical drug reviews.

---

## 📈 Executive Summary: Final Evaluation Results

The models were systematically tested across essential binary metrics (Accuracy, Precision, Recall, and F1-Score). The custom **Enhanced BiLSTM + Attention Model** outperformed baseline networks, capturing key semantic relationships within dense medical text.

### Final Performance Metrics:
| Model Architecture | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **ANN Baseline** (TF-IDF Vectorized) | 81.00% | 0.8700 | 0.8739 | 0.8719 |
| **BiLSTM Main** (Sequential Padding) | 80.67% | 0.8402 | **0.9122** | 0.8747 |
| **Enhanced Model** (GloVe + BiLSTM + Attention) | **83.00%** | **0.8977** | 0.8694 | **0.8833** |

### Key Experimental Insights:
1. **The Attention Advantage:** Integrating a specialized `SimpleAttention` layer pushed the network's overall classification accuracy to its peak (**83.00%**) and maxed out model Precision (**0.8977**), preventing false positive sentiment assignments.
2. **BiLSTM Recall Spike:** The standard BiLSTM model recorded the highest structural Recall (**91.22%**), proving highly sensitive at tracking and capturing underlying positive user sentiments.

---

## 🛠️ Pipeline Implementation & Data Engineering

### 1. Data Cleaning & Label Mapping
* **Source Integrity:** Extracted an initial data block containing 53,766 instances. 
* **Sentiment Stratification:** Extraneous, neutral row parameters containing ratings of `5` or `6` were expunged to prevent model boundary blurring. 
* **Target Vectorization:** Created a strict binary target variable (`sentiment`):
  * **`1` (Positive):** For user ratings $\ge 7$.
  * **`0` (Negative):** For user ratings $< 7$.

### 2. Preprocessing & Embedding Strategies
* **TF-IDF Vectorizer:** Constrained to a max feature matrix of 2,000 components with English stopword boundaries for the baseline layer.
* **Token Padding:** Transformed continuous text blocks into a fixed sequential matrix length of 120 elements using a 5,000-word index tokenizer.
* **GloVe Weights Transfer:** Transferred pre-trained semantic weights from Stanford NLP's 100-dimensional continuous bag-of-words array (`glove.6B.100d.txt`) to initialize and boost the performance of the final deep learning pipeline.

---

## 🔬 Deep Learning Architectures Tested

### Scenario A: Baseline Dense ANN
A simple feedforward neural network utilizing input dropout vectors ($30\%$) paired over dense spatial hidden layers (128 $\rightarrow$ 64 units) run on top of standard sparse TF-IDF text features.

### Scenario B: Sequential BiLSTM
A bidirectional recurrence layer utilizing 64 processing units to maintain semantic timeline order across both trailing and forward text tokens, optimized with an input embedding vector mapping layer.

### Scenario C: Enhanced Attention Model (Winner)
A complex network that forces the model to weigh clinically meaningful terms over grammatical fillers. It maps input sequences to pre-trained GloVe embeddings, routes them through a Bidirectional LSTM network, filters the output via a custom `SimpleAttention` layer, and adds a final Dense sequence drop layer ($40\%$).

---

## 🖼️ Generated Artifacts
The program automatically builds and saves diagnostic evaluation summaries to the root path:
* `perbandingan_performa_skenario.png`: A high-definition, multi-variable Seaborn bar chart benchmarking performance changes across the experimental setups.

---

## 🚀 How to Run the Environment

### Prerequisites
Install the target sequence parsing and optimization libraries:
```bash
pip install pandas numpy tensorflow scikit-learn matplotlib seaborn keras-tuner
