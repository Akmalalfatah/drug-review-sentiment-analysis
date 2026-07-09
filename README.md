# NLP Analysis & Algorithmic Experimentation: Drug Review Sentiment

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1A0FG3Ae4JjmYzFgM5SPnSx-U4enzuqrJ?usp=sharing)

An experimental Natural Language Processing (NLP) and unsupervised learning framework that builds, evaluates, and benchmarks **K-Means**, **Agglomerative Hierarchical Clustering**, and **DBSCAN** across three distinct textual processing scenarios on a medical drug review dataset.

---

## 🧪 Experimental Scenarios

To isolate the impact of lexical cleaning on cluster density, the pipeline structures text data into three distinct comparative workflows before running feature extraction via `TF-IDF`:

1. **Scenario 1 (Raw/Minimal Processing):** Basic case retaining standard structure, case variances, and native textual anomalies.
2. **Scenario 2 (Standard Text Cleaning):** Converts all instances to lowercase, strips punctuation, numbers, and filters out high-frequency structural stopwords.
3. **Scenario 3 (Advanced Text Normalization):** Incorporates comprehensive text cleaning combined with **Lemmatization** or **Stemming** to reduce tokens to their base linguistic root forms.

---

## 🛠️ Pipeline Architecture

### 1. Preprocessing & Extraction Layer
* Text vectors are engineered utilizing adjusted Term Frequency-Inverse Document Frequency (`TF-IDF`) tokenizers to parse semantic drug review vocabularies.
* Establishes low-dimensional mapping rules to evaluate high-dimensional lexical weights.

### 2. Unsupervised Modeling & Tuning
* **K-Means:** Centroid tracking optimized over initialization variances to capture distinct sentiment clusters.
* **Agglomerative Clustering:** Tree-based hierarchical distance mapping evaluated across multiple spatial linkage strategies.
* **DBSCAN:** Density-based grouping engineered using automated grid sweeps over neighborhood boundaries ($\epsilon$ and $MinPts$) to separate dense core review groupings from chaotic structural noise.

---

## 📈 Evaluation & Cluster Validation

The pipeline automatically runs comparative validations across all models and scenarios using three industry-standard cluster validation criteria:
* **Silhouette Coefficient:** Measures internal cluster cohesion and boundary separation.
* **Davies-Bouldin Index (DBI):** Evaluates cluster packing and inter-cluster distance (closer to 0 indicates better clustering).
* **Calinski-Harabasz Index:** Calculates the variance ratio criterion to evaluate geometric cluster stability.

*For an in-depth, rigorous breakdown of the mathematical results, performance tables, and spatial insights across the 3 scenarios, see the companion [EVALUATION.md](./EVALUATION.md) file.*

---

## 🖼️ Generated Visual Artifacts
The experiment generates and stores multiple high-resolution scatter, line, and bar visualization matrices in the workspace root directory:
* **$k$-Distance Diagnosis Graphs:** Used to isolate optimal density curves for structural DBSCAN configurations.
* **Silhouette Score Benchmarks:** Comparative bar charts measuring text separation quality across models.
* **2D Semantic Scatter Plots:** Dimensionality-reduced projections charting text clustering locations and filtered noise boundaries.

---

## 🚀 How to Run the Environment

### Prerequisites
Install the core text engineering and vectorization dependencies:
```bash
pip install numpy pandas scikit-learn nltk spacy seaborn matplotlib
