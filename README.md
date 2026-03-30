# Convex Optimization for Machine Learning

**Convex Optimization Analysis on the MAGIC Gamma Telescope Dataset**

> Amin Borqal — Università degli Studi di Bergamo, A.Y. 2024/2025

---

## Overview

This project analyzes the **convergence of optimization algorithms** applied to a real-world binary classification problem, in the framework of convex, smooth, and Lipschitz functions.

The task is to classify cosmic-ray events recorded by the **MAGIC Gamma Telescope** as either gamma-ray signal or hadronic background, solved via **logistic regression**.

---

## Dataset

The [MAGIC Gamma Telescope dataset](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) (UCI ML Repository, ID: 159) contains simulated Cherenkov shower images from the MAGIC telescope at La Palma, Canary Islands.

| Property | Value |
|---|---|
| Observations | 19,020 |
| Features | 10 Hillas parameters |
| Missing values | None |
| Task | Binary classification |
| Gamma (signal) | 12,332 (64.8%) |
| Hadron (background) | 6,688 (35.2%) |
| After preprocessing | **9 features** |

### Features (Hillas Parameters)

Shape descriptors of the ellipse fitted to the Cherenkov shower image:

| Feature | Physical Meaning | Unit |
|---|---|---|
| fLength | Major axis of shower ellipse | mm |
| fWidth | Minor axis of shower ellipse | mm |
| fSize | log₁₀ of total Cherenkov light collected | photons |
| fConc | Ratio of 2 brightest pixels / fSize | — |
| fAsym | Distance from brightest pixel to ellipse centre | mm |
| fM3Long | 3rd moment along the major axis (skewness) | mm |
| fM3Trans | 3rd moment along the minor axis | mm |
| fAlpha | Angle of major axis with direction to source | deg |
| fDist | Distance from camera centre to ellipse centre | mm |

`fConc1` (Pearson r = 0.98 with `fConc`) was dropped during preprocessing.

---

## Problem Setting

The classification is formulated as minimization of the **binary cross-entropy** (negative log-likelihood):

$$\min_{w} f(w) = -\frac{1}{n}\sum_{i=1}^{n}\bigl[y_i \log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\bigr]$$

The loss is **strictly convex** and **L-smooth**, enabling convergence guarantees.

| Constant | Formula | Value |
|---|---|---|
| L (smoothness) | ‖AᵀA‖₂ / (4n) | 0.8769 |
| μ (strong convexity) | λ_min(AᵀA) / (4n) | 0.0311 |
| κ = L/μ (condition number) | — | 28.24 |
| f(w*) (optimal value) | — | 0.4587 |

---

## Algorithms Implemented

### Gradient Descent (`GradientDescent.ipynb`)

| Variant | Step Size γ | Rate |
|---|---|---|
| Naive | 0.01 (fixed) | no guarantee |
| Bounded gradient | R / (B√T) | O(1/√T) |
| L-Smooth | 1/L | O(1/T) |
| Strongly convex | 2/(L+μ) | O(ρᵀ) |

### Mini-Batch SGD + Adaptive Methods (`SGD_magic.ipynb`)

Mini-batch size m = 64, epochs = 40.

| Variant | Step Size γ_t | Rate |
|---|---|---|
| SGD Naive | 0.1 (fixed) | no guarantee |
| SGD Bounded | R / (B√T) | O(1/√T) |
| SGD Strongly Convex | γ₀/(t+1), γ₀=1/μ | O(1/T) |
| AdaGrad | per-coordinate adaptive | — |
| Adam (β₁=0.9, β₂=0.999) | momentum + adaptive | — |

### Newton's Method (`Newton_magic.ipynb`)

$$w_{t+1} = w_t - [\nabla^2 f(w_t)]^{-1} \nabla f(w_t)$$

Implemented via `np.linalg.solve` (no explicit matrix inversion). Achieves **quadratic convergence**, reaching machine precision (~10⁻¹⁵) in just **20 iterations**.

---

## Results

### Final Comparison (T = 100 for GD/SGD, 40 epochs for adaptive, T = 20 for Newton)

| Algorithm | f(w_T) − f(w*) | Time (ms) |
|---|---|---|
| GD Naive | 1.47 × 10⁻¹ | 87 |
| GD Bounded | 7.61 × 10⁻² | 315 |
| GD Smooth (1/L) | 1.44 × 10⁻⁴ | 992 |
| GD Strongly Convex | 4.03 × 10⁻⁶ | 202 |
| SGD Naive | 1.67 × 10⁻⁴ | 248 |
| SGD Bounded | 3.51 × 10⁻³ | 388 |
| SGD Strongly Convex | 3.6 × 10⁻⁵ | 183 |
| **AdaGrad** | **7.42 × 10⁻⁶** | 271 |
| Adam | 3.35 × 10⁻⁴ | 371 |
| **Newton** | **≈ 10⁻¹⁵** | **37** |

### Classification Performance (Newton's Method)

| Metric | Value |
|---|---|
| Accuracy | **79.03%** |
| Gamma recall | 90% |
| Hadron recall | 59% |

---

## Repository Structure

```
.
├── Data_preparation_magic.ipynb   # EDA, preprocessing, feature engineering
├── GradientDescent.ipynb          # GD variants (naive, bounded, smooth, str. cvx)
├── SGD_magic.ipynb                # Mini-batch SGD, AdaGrad, Adam
├── Newton_magic.ipynb             # Newton's method vs GD comparison
└── main.pdf                       # Beamer presentation slides
```

> The dataset (`Data/magic_clean.csv`) is not included. Download it from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) and place it in `Data/magic_clean.csv`.

---

## References

- R. K. Bock et al., *Methods for multidimensional event classification: a case study using images from a Cherenkov gamma-ray telescope*. Nuclear Instruments and Methods A, 516(2–3):511–528, 2004.
- UCI Machine Learning Repository. *MAGIC Gamma Telescope Data Set*. Dataset ID: 159.
- F. Maggioni, *Optimization* (course materials). Università degli Studi di Bergamo, A.Y. 2024/2025.
- S. Sra, S. Nowozin, S. J. Wright (eds.), *Optimization for Machine Learning*. MIT Press, 2012.
