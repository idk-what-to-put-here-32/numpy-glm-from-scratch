# Poisson GLM from Scratch
### Bare-Metal Implementation of Actuarial Frequency Modelling using NumPy & Newton-Raphson.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/Library-NumPy-orange)
![GLM](https://img.shields.io/badge/Model-Poisson%20GLM-red)
![Status](https://img.shields.io/badge/Status-Complete-green)

## **Project Overview**

This project is a fundamental reconstruction of a Generalized Linear Model (GLM) solver, built entirely from scratch using **NumPy**. It strips away the abstraction of high-level libraries (like `statsmodels` or `scikit-learn`) to expose the mathematical engine that drives actuarial pricing.

The project models **Claim Frequency** using the French Motor Third-Party Liability dataset (ID 41214). Instead of calling a `.fit()` method, it explicitly implements the **Newton-Raphson** optimisation algorithm (Iteratively Reweighted Least Squares) to solve for Maximum Likelihood Estimates (MLE).

This tool validates the mathematical theory behind insurance rating, handling matrix operations, link functions, and exposure offsets manually to quantify risk factors such as Driver Age and Vehicle Power.

## **Key Features**

### **1. The Mathematical Engine**
The core of this project is a custom-built training function that solves the GLM maximization problem using matrix algebra:
* **Newton-Raphson Method:** Implements the iterative update rule $\beta_{new} = \beta_{old} + (X^T W X)^{-1} X^T W z$ manually.
* **Matrix Operations:** explicitly calculates the **Weighted Design Matrix** ($X^T W X$) and the **Score Vector** ($X^T W z$) at every iteration.
* **Numerical Stability:** Uses `numpy.linalg.solve` rather than direct inversion for stability.

### **2. Actuarial Frequency Modelling**
* **Poisson Distribution:** Models claim counts suitable for rare events in insurance.
* **Log-Link Function:** Ensures predictions remain non-negative ($\mu = e^{X\beta}$).
* **Exposure Handling:** Incorporates policy duration (Exposure) as a strict offset in the linear predictor, crucial for rate-based pricing:
    $$\ln(\mu) = \ln(\text{Exposure}) + \beta_0 + \beta_1 X_1 + ...$$

### **3. Risk Visualization & Analysis**
* **Risk Ratios:** Calculates the relative risk difference between demographic groups (e.g., 20-year-old vs. 50-year-old drivers).
* **Convergence Tracking:** Monitors the Mean Squared Error (MSE) and coefficient stability across Newton-Raphson iterations.
* **Factor Plots:** Visualises the non-linear relationship between age and claim frequency.

## **Project Layout**

```text
.
├── notebooks/
│   └── poisson_glm_from_scratch.ipynb   # Main logic: Data loading, Matrix Maths, Training
│
├── plots/                               # Generated output visualizations
│   └── glm_age_frequency_plot.png
│
├── .gitignore
├── README.md
└── requirements.txt                     # Dependencies (NumPy, Pandas, Matplotlib)
```
## Installtion 

### Prerequisites
Ensure you have the following installed before proceeding:
* **Python 3.9** or higher
* **pip** (Python package installer)

### Setup
Run the following commands to clone the repository and install the necessary dependencies:

```bash
# Clone the repository
git clone [https://github.com/yourusername/Poisson-GLM-From-Scratch.git](https://github.com/yourusername/Poisson-GLM-From-Scratch.git)

# Navigate to the project directory
cd numpy-glm-from-scratch

# Install dependencies
pip install -r requirements.txt
```
(Note: Scikit-learn is used solely for fetching the OpenML dataset, not for modelling.)

## Usage

### 1. Run the Jupyter Notebook
```bash
jupyter notebook
```
### 2. Open the Jupyter Notebook
Click `poisson_glm_from_scratch.ipynb`.

### 3. Monitor Convergence
The notebook will output the log-likelihood maximization steps in real-time:
```text
Training Poisson GLM using Newton-Raphson method...
============================================================
Iteration 1:
  beta = [-8.8166 -0.0004  0.0006]
  Mean of mu = 0.5286

Iteration 2:
  beta = [-1.5951 -0.0014  0.0019]
  Mean of mu = 0.2150
...
```

### 4. Visualise 
The notebook will also create a plot of how the predicted claim frequency varies with driver age.

![graph](./glm_output.png)

## Motivation 
While modern libraries like `H2O` or `statsmodels` make modelling easy, they act as "black boxes." I wanted to build a GLM from the ground up to deeply understand the Iteratively Reweighted Least Squares (IRLS) algorithm that sits as the underlying mathematical foundation of the insurance industry. 

By manually handling the Hessian Matrix and Gradient Vector, this project bridges the gap between my mathematical knowledge and real world data, demonstrating exactly how a GLM is built from insurance data.