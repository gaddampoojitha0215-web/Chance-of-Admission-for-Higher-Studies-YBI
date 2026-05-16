# Chance of Admission for Higher Studies Prediction

This repository contains a simple yet effective machine learning project that predicts the **Chance of Admission** for higher studies. It utilizes a **Linear Regression** model to analyze a student's profile based on various standardized test scores, academic performance, and other contributing factors.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset Details](#dataset-details)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Model Evaluation Metrics](#model-evaluation-metrics)

## Project Overview
The objective of this project is to help students estimate their chances of getting admitted to a university for higher studies (like Master's programs) given their current academic metrics. The script trains a basic Linear Regression model and manually calculates predictions using stored coefficients for demonstration purposes.

## Dataset Details
The dataset used in this project is the **Admission Chance Dataset**, fetched directly from the YBI Foundation dataset repository.
- **Source**: [Admission Chance Dataset (CSV)](https://github.com/ybifoundation/Dataset/raw/main/Admission%20Chance.csv)
- The dataset is processed and used to train and test the predictive model.

## Features
The model relies on the following features (independent variables) to predict the Chance of Admission (dependent variable):
1. **GRE Score**: Student's GRE test score
2. **TOEFL Score**: Student's TOEFL test score
3. **University Rating**: Rating of the university (out of 5)
4. **SOP**: Statement of Purpose strength (out of 5)
5. **LOR**: Letter of Recommendation strength (out of 5)
6. **CGPA**: Undergraduate Cumulative Grade Point Average (out of 10)
7. **Research**: Research experience (1 for Yes, 0 for No)

## Technologies Used
- **Python 3.x**
- **Pandas**: For data manipulation and reading CSV files.
- **NumPy**: For numerical computations and array operations.
- **Scikit-Learn**: For splitting the dataset, training the `LinearRegression` model, and evaluating error metrics.

## Installation & Setup

1. **Clone this repository** (if you haven't already):
   ```bash
   git clone https://github.com/gaddampoojitha0215-web/Chance-of-Admission-for-Higher-Studies-YBI.git
   cd Chance-of-Admission-for-Higher-Studies-YBI
   ```

2. **Install Required Libraries**:
   Make sure you have `pandas`, `numpy`, and `scikit-learn` installed. You can install them via pip:
   ```bash
   pip install pandas numpy scikit-learn
   ```

## Usage

Simply run the Python script `Myproj-ybi.py`:

```bash
python Myproj-ybi.py
```

**What the script does:**
1. Loads the admission dataset directly from a URL.
2. Splits the dataset into a training set (70%) and a testing set (30%).
3. Fits a `LinearRegression` model on the training data.
4. Makes predictions on the test set and calculates evaluation metrics.
5. Demonstrates how to make a prediction for a single *new* student profile using predefined coefficients and intercept.

## Model Evaluation Metrics
When the script runs, it outputs the following metrics to show the model's accuracy on the test data:
- **Mean Absolute Error (MAE)**
- **Mean Absolute Percentage Error (MAPE)**
- **Mean Squared Error (MSE)**

*It also outputs the custom prediction score based on the hardcoded student profile to demonstrate model inference.*