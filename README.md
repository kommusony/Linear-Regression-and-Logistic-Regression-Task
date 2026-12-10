# 📊 Linear Regression and Logistic Regression | Machine Learning Tasks

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-yellow?logo=scikitlearn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

This repository contains two hands-on Machine Learning implementations completed as part of the **Algorithm-Based Daily Tasks**.

The project demonstrates two important supervised learning algorithms:

1. **Linear Regression** – used to predict continuous numerical values.
2. **Logistic Regression** – used to predict categorical outcomes through classification.

Both tasks follow the machine learning workflow, including dataset selection, data exploration, preprocessing, model training, prediction, evaluation, and visualization.

The objective is to understand the differences between regression and classification and gain practical experience implementing both algorithms using Python and Scikit-learn.

## 🎯 Project Objectives

- Understand supervised machine learning algorithms.
- Select suitable datasets for regression and classification.
- Perform exploratory data analysis.
- Handle missing values and duplicate records where required.
- Prepare input features and target variables.
- Apply appropriate data preprocessing techniques.
- Split datasets into training and testing sets.
- Train Linear Regression and Logistic Regression models.
- Generate predictions using unseen test data.
- Evaluate model performance using appropriate metrics.
- Visualize actual and predicted results.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine learning algorithms |
| Jupyter Notebook | Model development and experimentation |

## 📁 Project 1: Linear Regression

### Overview

Linear Regression is a supervised machine learning algorithm used to predict a continuous numerical target variable based on one or more independent features.

The objective of this task is to build a regression model, understand the relationship between input features and the target variable, and predict numerical values.

### Workflow

1. Select and load a suitable regression dataset.
2. Explore the dataset using Pandas.
3. Inspect data types, missing values, and duplicates.
4. Perform necessary data preprocessing.
5. Identify independent variables (X) and the continuous target variable (y).
6. Split the dataset using `train_test_split()`.
7. Create and train a `LinearRegression` model.
8. Generate predictions using the test dataset.
9. Evaluate the model using regression metrics.
10. Visualize actual versus predicted values.
11. Test the model with a new, unseen data point.

### Algorithm Used

`LinearRegression()` from Scikit-learn.

The model estimates a linear relationship between input features and the target variable.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| MSE | Measures average squared prediction error |
| RMSE | Measures prediction error in the target's original unit |
| R² Score | Measures how much target variation is explained by the model |

### Visualizations

- Actual vs. Predicted Values
- Regression Line (where applicable)
- Model Performance Analysis

## 📁 Project 2: Logistic Regression

### Overview

Logistic Regression is a supervised machine learning algorithm used for classification problems.

Unlike Linear Regression, Logistic Regression predicts categorical outcomes rather than continuous numerical values.

The objective of this task is to build a classification model that learns patterns from input features and predicts the appropriate class label.

### Workflow

1. Select and load a suitable classification dataset.
2. Explore the dataset and understand its features.
3. Check missing values and duplicate records.
4. Identify categorical and numerical columns.
5. Perform necessary data cleaning.
6. Encode categorical variables where required.
7. Separate input features (X) and categorical target (y).
8. Apply feature scaling using `StandardScaler()` where appropriate.
9. Split the dataset using `train_test_split()`.
10. Create and train a `LogisticRegression` model.
11. Generate predictions on test data.
12. Compare actual and predicted class labels.
13. Evaluate the classification model.

### Algorithm Used

`LogisticRegression()` from Scikit-learn.

Logistic Regression estimates class probabilities and uses a decision threshold to assign predicted class labels.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Measures the proportion of correct predictions |
| Precision | Measures how many predicted positives are actually positive |
| Recall | Measures how many actual positives are correctly identified |
| F1-score | Balances precision and recall |
| Confusion Matrix | Summarizes correct and incorrect classifications |
| Classification Report | Provides detailed classification metrics |

### Visualizations

- Confusion Matrix
- Actual vs. Predicted Class Comparison
- Classification Performance Analysis

## 🔍 Linear Regression vs. Logistic Regression

| Comparison | Linear Regression | Logistic Regression |
|---|---|---|
| Learning Type | Supervised Learning | Supervised Learning |
| Problem Type | Regression | Classification |
| Target Variable | Continuous numerical | Categorical |
| Main Purpose | Predict numerical values | Predict class labels |
| Scikit-learn Class | `LinearRegression` | `LogisticRegression` |
| Evaluation | MAE, MSE, RMSE, R² | Accuracy, Precision, Recall, F1 |
| Prediction | Numerical output | Class or class probability |

## 🔄 Overall Machine Learning Workflow

1. Dataset selection
2. Data loading
3. Exploratory Data Analysis
4. Data cleaning and preprocessing
5. Feature and target selection
6. Train-test splitting
7. Model building
8. Model training
9. Prediction
10. Model evaluation
11. Visualization
12. Testing with unseen data

## 📂 Repository Structure

```text
Linear-Regression-and-Logistic-Regression-Task/
│
├── Linear Regression/
│   └── Linear Regression assignment files
│
├── Logistic Regression/
│   └── Logistic Regression assignment files
│
├── Linear and Logistic regression task.zip
│
└── README.md
```

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/kommusony/Linear-Regression-and-Logistic-Regression-Task.git
```

### 2. Navigate to the Project Folder

```bash
cd Linear-Regression-and-Logistic-Regression-Task
```

### 3. Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the Projects

- Open the `Linear Regression` folder to explore the regression task.
- Open the `Logistic Regression` folder to explore the classification task.
- Execute the notebook cells in order.

## 💡 Key Learning Outcomes

Through these tasks, I gained practical experience in:

- Understanding supervised learning.
- Differentiating regression and classification.
- Implementing Linear Regression using Scikit-learn.
- Implementing Logistic Regression using Scikit-learn.
- Performing data preprocessing and feature selection.
- Applying train-test splitting.
- Understanding feature scaling and categorical encoding.
- Evaluating regression and classification models.
- Visualizing model predictions and performance.
- Testing trained models with unseen data.

## 🔮 Future Enhancements

- Experiment with multiple datasets.
- Apply cross-validation.
- Perform hyperparameter tuning.
- Compare different regression and classification algorithms.
- Build interactive prediction applications using Streamlit or Gradio.
- Deploy trained models for practical use.

## 👩‍💻 Author

**Sony Kommu**

Artificial Intelligence and Machine Learning

- GitHub: https://github.com/kommusony
- LinkedIn: https://www.linkedin.com/in/kommu-sony-b02544335/

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback.

**Thank you for visiting my project!**
