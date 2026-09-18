# Unsupervised Behavioral Clustering & Evaluation Engine

An end-to-end unsupervised learning pipeline that segments high-dimensional behavioural data, determines optimal cluster topology quantitatively, and benchmarks partition-based vs. density-based algorithms.

---

## Overview

Most clustering implementations rely on arbitrary choices for $k$ and assume spherical cluster boundaries. This project implements a structured unsupervised workflow:
* Handles feature magnitude variance using robust preprocessing.
* Evaluates mathematical cluster separation using **Silhouette Analysis** and the **Davies-Bouldin Index**.
* Benchmarks **K-Means** against **DBSCAN** to isolate edge-case noise and capture arbitrary cluster geometry.
* Reduces dimensional complexity using **Principal Component Analysis (PCA)** for visual interpretability.

---

## The Core Role of Distance Metrics

Unsupervised clustering algorithms rely fundamentally on geometric distance functions to quantify similarity, establish spatial neighborhoods, and determine cluster boundaries.

### Mathematical Formulations

The **Minkowski Distance** provides a generalized metric framework across $n$-dimensional vector spaces:

$$D(\mathbf{x}, \mathbf{y}) = \left( \sum_{i=1}^{n} \vert{}x_i - y_i\vert{}^p \right)^{\frac{1}{p}}$$

The choice of parameter $p$ directly governs the topological assumptions of the clustering algorithm:

* **Manhattan Distance ($p = 1$, $L_1$ Norm):**
  $$D(\mathbf{x}, \mathbf{y}) = \sum_{i=1}^{n} \vert{}x_i - y_i\vert{}$$
  Measures rectilinear grid paths. Robust against extreme feature values and heavy-tailed distributions because error terms are not squared.
* **Euclidean Distance ($p = 2$, $L_2$ Norm):**
  $$D(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{i=1}^{n} (x_i - y_i)^2}$$
  Measures straight-line geometric separation. Assumes isotropic, spherical variance around cluster centres. Used as the default loss metric in K-Means (minimizing within-cluster sum of squares).
* **Chebyshev Distance ($p \to \infty$, $L_\infty$ Norm):**
  $$D(\mathbf{x}, \mathbf{y}) = \max_{i} \vert{}x_i - y_i\vert{}$$
  Reflects dominance driven strictly by the single coordinate axis with the largest individual discrepancy.

### Metric Selection Trade-offs

| Metric | Primary Use Case | Sensitivity to Outliers | Geometry / Cluster Shape |
| :--- | :--- | :--- | :--- |
| **Manhattan ($L_1$)** | High-dimensional data, sparse features, robust medoid clustering | Low | Diamond / Rhombus boundaries |
| **Euclidean ($L_2$)** | Standard continuous spaces with normalized distributions | High (squares differences) | Spherical / Circular hyperspheres |
| **Cosine Distance** | Text embeddings, sparse behavioral interaction vectors | Low (ignores vector magnitude) | Angular orientation ($1 - \cos \theta$) |

### Feature Scale Sensitivity
Distance metrics compute separation directly over numerical coordinate deltas. If one feature spans $[0, 100000]$ (e.g., annual income) and another spans $[1, 5]$ (e.g., activity rating), the unscaled distance is entirely dominated by the higher-magnitude axis. This collapses high-dimensional topology into a single dimension. Rigorous feature scaling (`StandardScaler` or `RobustScaler`) is mandatory before computing any Minkowski variant.

---

## Comparative Model Performance

| Algorithm | Distance / Hyperparameter Strategy | Silhouette Score (↑) | Davies-Bouldin (↓) | Noise Points Isolated |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means** | Euclidean ($L_2$), Elbow Method ($k=4$) | *0.58* | *0.82* | 0 (Forces all into clusters) |
| **DBSCAN** | Euclidean ($L_2$), $k$-dist graph ($\varepsilon=0.45$, $min\_samples=5$) | *0.64* | *0.71* | 18 outliers flagged |

*(Note: Replace sample metrics above with your computed values).*

---

## Key Insights & Cluster Profiles

* **Cluster 0 (High Activity / Low Volume):** Rapid transactional frequency characterised by lower individual volume.
* **Cluster 1 (High Value Core):** High consistency, high retention score, representing primary domain drivers.
* **Cluster 2 (Low Engagement):** Sparse interaction records; primary candidate for reactivation or targeted pruning.
* **Noise / Outliers (DBSCAN Only):** Identified erratic behavioural anomalies without distorting the centroid calculations of valid segments.

---

## Project Structure

```text
├── data/
│   └── raw/                   # Input dataset (or fetch script)
├── notebooks/
│   └── exploratory_eda.ipynb  # Initial distribution checks
├── src/
│   ├── preprocess.py          # Scaling, outlier treatment & normalization
│   ├── clustering.py          # Model fits, hyperparameter sweeps
│   └── metrics.py             # Silhouette and Davies-Bouldin calculations
├── figures/                   # Generated cluster scatter plots & dendrograms
├── requirements.txt           # Environment dependencies
├── LICENSE                    # MIT License
└── README.md
