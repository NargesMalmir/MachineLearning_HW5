# Machine Learning — Assignment 5

This repository contains the analytical report and Python implementations for **Machine Learning Homework 5**, covering **Probability & Optimization**, **Polynomial & Ridge Regression**, **Perceptron**, **Neural Network Representations**, **Loss Functions**, and **Deep Learning Initialization & Stability**.

## Topics Covered

### 1. Theoretical & Analytical Foundations (Questions 1–3, 5–9)
* **Maximum Likelihood Estimation (Question 1):**
  * Derived the closed-form MLE $\hat{\theta} = \frac{n}{\sum_{i=1}^{n} \ln x_i}$ for the power-law distribution $P(x \mid \theta) = \theta x^{-\theta - 1}$.
* **Logistic Regression with One Feature (Question 2):**
  * Derived the cross-entropy loss gradient $\frac{\partial J}{\partial \alpha} = y - s(x - \alpha)$ and the corresponding SGD update rule $\alpha \leftarrow \alpha + \epsilon(s(x - \alpha) - y)$.
* **L2-Regularized Linear Regression with Newton's Method (Question 3):**
  * Derived the gradient and constant positive-definite Hessian $H = 2(X^\top X + \lambda I)$, proving that a single Newton step recovers the exact global minimizer $w^* = (X^\top X + \lambda I)^{-1}X^\top y$ from any initial guess $w_0$.
* **Perceptron & Feature Transformations (Question 5):**
  * Computed single-step weight updates and proved non-convergence for a no-bias perceptron on non-linearly separable points.
  * Evaluated candidate feature mappings, showing that $\phi(x, y) = [x, y, x^2, 1]$ achieves linear separability, constructed explicit separating weights for $[x, y, x^2 + y^2, 1]$, and proposed an alternative separable mapping $[x, y, x^2 + y, 1]$.
* **Neural Network Representations (Question 6):**
  * Analyzed the expressive power of 7 computation graphs (G1–G7) composed of affine and ReLU layers across 8 target functions, constructed exact weights/biases for G1–G5, and explained why smooth nonlinearities like $\log(x)$ cannot be represented exactly by piecewise-linear ReLU networks.
* **Loss Functions & Label Noise (Question 7):**
  * Proved the equivalence between Maximum Likelihood Estimation and multi-class cross-entropy minimization.
  * Derived a label-noise-robust binary cross-entropy loss for symmetric flip probability $\epsilon$, and formulated the cross-entropy loss with a `tanh` output activation for targets $t \in \{-1, +1\}$.
* **Stochastic Stability & the "Dead ReLU" Problem (Question 8):**
  * Derived the Gaussian pre-activation distribution $z \sim \mathcal{N}(b, n\sigma_w^2\sigma_x^2)$ and activation probability $P(a > 0) = \Phi(b / \sigma_z)$.
  * Showed that for $b = -3\sigma_z$, $P(a > 0) \approx 0.00135$ ($\approx 1.35$ active neurons out of 1,000), proved zero gradient flow for inactive neurons, and discussed Leaky ReLU as a mitigation.
* **Variance Preservation & Xavier Initialization (Question 9):**
  * Derived forward ($\text{Var}(W) = 1/n_{\text{in}}$) and backward ($\text{Var}(W) = 1/n_{\text{out}}$) variance constraints and the Xavier/Glorot compromise $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$.
  * Analyzed depth-dependent variance propagation $G^L$ and evaluated **FP16** numerical risks (overflow, precision loss, underflow) for a 150-layer network with $\epsilon = 0.02$ (variance amplification factor $(1.02)^{150} \approx 19.5$).

### 2. Practical Implementations (Question 4)
* **Part A — Polynomial Regression (`data_A.csv`):**
  * Implemented closed-form polynomial regression using the normal equations for degrees $d \in \{1, 3, 9\}$, illustrating underfitting at $d = 1, 3$ and accurate sinusoidal fitting at $d = 9$.
* **Part B — Model Complexity & Ridge Regularization (`data_B_train.csv`, `data_B_val.csv`):**
  * Swept polynomial degrees $d = 1 \dots 12$ to compare Training vs. Validation MSE, identifying underfitting ($d \le 4$), optimal generalization ($d \in [7, 9]$), and severe overfitting ($d \ge 10$, with Validation MSE peaking near $1.45$ at $d = 11$).
  * Applied L2 (Ridge) regularization at $d = 12$ across 50 log-spaced values $\lambda \in [10^{-6}, 10^2]$, demonstrating optimal validation error around $\lambda \approx 10^{-3}\text{–}10^{-2}$ and underfitting at large $\lambda$.

## Repository Structure
* `report_810101502.pdf` — Complete analytical solutions, mathematical proofs, and regression analysis plots.
* `Q4_PartA_Polynomial_Regression.ipynb` — Polynomial regression fits for degrees $d = 1, 3, 9$ on `data_A.csv` *(نام دقیق فایل نوت‌بوک بخش A را جایگزین کنید)*.
* `Q4_PartB_Ridge_Regularization.ipynb` — Bias-variance tradeoff across polynomial degrees and Ridge regularization ($\lambda$ sweep) on `data_B_train.csv` and `data_B_val.csv` 

## Tools & Libraries
* **Language & Environment:** Python 3, Jupyter Notebook
* **Libraries:** `NumPy`, `Pandas`, `Matplotlib`
```[cite: 228, 232, 233, 234, 235, 236, 237, 238, 239, 240, 242, 244, 246, 247, 248, 249, 251, 252, 254, 255, 257, 259, 261, 262, 263, 265, 266, 269, 270, 272, 275, 276, 277, 278, 279, 280, 281]

فقط در بخش `Repository Structure` نام واقعی دو فایل `.ipynb` خودتان را جایگزین کنید.
