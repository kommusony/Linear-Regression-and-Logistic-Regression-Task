# 📊 Linear Regression & Logistic Regression – Supervised Machine Learning Projects

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![Algorithms](https://img.shields.io/badge/Algorithms-Linear%20%26%20Logistic%20Regression-success)

**Programming Language:** Python  
**Libraries:** Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn  
**Algorithms:** Linear Regression | Logistic Regression  
**Techniques:** Data Cleaning | EDA | Data Preprocessing | Encoding | Feature Scaling | Train-Test Split | Model Training | Prediction | Model Evaluation  
**Environment:** Jupyter Notebook

---

## 📌 1. Project Overview

This repository contains the practical implementation of two fundamental supervised machine learning algorithms: **Linear Regression and Logistic Regression**.

The project focuses on understanding how machine learning models learn from data, identify patterns between independent and dependent variables, generate predictions, and evaluate model performance.

Two different machine learning problems are addressed:

1. **Linear Regression – Regression Analysis:** Building a model to predict continuous numerical values using independent input features.
2. **Logistic Regression – Classification Analysis:** Building a classification model to predict categorical outcomes based on input features.

The implementations cover the complete machine learning workflow, including data exploration, preprocessing, model development, prediction, performance evaluation, and visualization.

## 🎯 2. Project Objectives

- Understand the fundamentals of supervised machine learning.
- Implement Linear Regression for continuous numerical prediction.
- Implement Logistic Regression for classification.
- Understand the difference between regression and classification.
- Perform Exploratory Data Analysis (EDA).
- Identify independent variables and dependent target variables.
- Handle missing values and duplicate records.
- Perform categorical data encoding where required.
- Apply feature scaling for numerical features.
- Split datasets into training and testing sets.
- Train machine learning models using Scikit-learn.
- Generate predictions using trained models.
- Evaluate models using appropriate performance metrics.
- Interpret model coefficients and intercept.
- Visualize actual and predicted results.
- Test trained models using new, unseen inputs.

## 🛠️ 3. Technologies and Tools Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Jupyter Notebook |
| Data Manipulation | Pandas |
| Numerical Computing | NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Data Preprocessing | LabelEncoder, StandardScaler |
| Regression Algorithm | Linear Regression |
| Classification Algorithm | Logistic Regression |
| Version Control | Git, GitHub |

### Python Libraries

- **Pandas:** Loading, exploring, cleaning, and manipulating datasets.
- **NumPy:** Numerical operations and array manipulation.
- **Matplotlib:** Visualizing actual and predicted values.
- **Seaborn:** Creating statistical visualizations and heatmaps.
- **Scikit-learn:** Data preprocessing, model training, prediction, and evaluation.

---

# 📈 4. Project 1 – Linear Regression

![Linear Regression](https://img.shields.io/badge/Algorithm-Linear%20Regression-success)

**Problem Type:** Supervised Learning – Regression  
**Model:** `LinearRegression()`  
**Target:** Continuous Numerical Variable

### 4.1 Project Description

Linear Regression is a supervised machine learning algorithm used to predict continuous numerical values by identifying the relationship between independent variables and a dependent variable.

In this project, a Linear Regression model is developed using a selected numerical dataset. The model learns relationships from training data and uses those relationships to predict numerical outcomes for test data and new inputs.

The implementation focuses on understanding the complete regression workflow, including data preparation, model training, prediction, evaluation, coefficient interpretation, and visualization.

### 4.2 Project Implementation

**1. Dataset Loading and Exploration**

- Import the required Python libraries.
- Load the selected dataset using Pandas.
- Display the first few records.
- Inspect the number of rows and columns.
- Understand column names and data types.
- Generate descriptive statistical summaries.

**2. Data Cleaning and Preprocessing**

- Check for missing values.
- Identify duplicate records.
- Handle data quality issues where necessary.
- Select relevant numerical features.
- Prepare the dataset for model development.

**3. Feature and Target Selection**

Separate the dataset into:

- `X` – Independent variables used as model inputs.
- `y` – Dependent variable containing the continuous numerical target.

**4. Train-Test Splitting**

Use `train_test_split()` to divide the dataset into training and testing sets.

The training data is used to learn the relationship between features and the target, while the testing data is used to evaluate predictions on unseen observations.

**5. Model Building and Training**

Create a Linear Regression model using Scikit-learn.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
```

**6. Model Prediction**

Generate predictions using the testing dataset.

```python
y_pred = model.predict(X_test)
```

**7. Regression Evaluation**

Evaluate the model using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

**8. Coefficient and Intercept Analysis**

Interpret the learned model parameters:

- `model.coef_` – Regression coefficients.
- `model.intercept_` – Model intercept.

These values help explain the relationship between input features and the predicted target.

**9. Actual vs. Predicted Visualization**

Create suitable visualizations to compare actual target values with the model's predictions and understand prediction performance.

**10. New Data Prediction**

Test the trained model using a new, unseen input and display the predicted continuous numerical value.

### 4.3 Important Python Methods and Functions

| Method / Function | Purpose |
|---|---|
| `pd.read_csv()` | Load the dataset |
| `head()` | Display initial records |
| `info()` | Inspect dataset information |
| `describe()` | Generate statistical summary |
| `isnull().sum()` | Identify missing values |
| `drop_duplicates()` | Remove duplicate records |
| `train_test_split()` | Split training and testing data |
| `LinearRegression()` | Initialize the model |
| `fit()` | Train the model |
| `predict()` | Generate predictions |
| `mean_absolute_error()` | Calculate MAE |
| `mean_squared_error()` | Calculate MSE |
| `np.sqrt()` | Calculate RMSE from MSE |
| `r2_score()` | Calculate R² Score |
| `coef_` | Retrieve model coefficients |
| `intercept_` | Retrieve model intercept |

### 4.4 Regression Evaluation Metrics

| Metric | Explanation |
|---|---|
| MAE | Measures the average absolute difference between actual and predicted values. |
| MSE | Measures the average squared prediction error. |
| RMSE | Measures prediction error in the original unit of the target variable. |
| R² Score | Measures the proportion of variation in the target explained by the model. |

### 4.5 Expected Project Outputs

The Linear Regression implementation produces:

- Trained Linear Regression model.
- Predicted numerical values.
- Actual vs. predicted comparison.
- MAE, MSE, RMSE, and R² Score.
- Model coefficients and intercept.
- Visualization of actual and predicted values.
- Prediction for a new, unseen input.

### 4.6 Learning from Linear Regression

This task provides practical experience in understanding regression problems, identifying relationships between numerical variables, training predictive models, interpreting model parameters, and evaluating prediction errors.

---

# 🎯 5. Project 2 – Logistic Regression

![Logistic Regression](https://img.shields.io/badge/Algorithm-Logistic%20Regression-blueviolet)

**Problem Type:** Supervised Learning – Classification  
**Model:** `LogisticRegression()`  
**Target:** Categorical Variable / Class Label

### 5.1 Project Description

Logistic Regression is a supervised machine learning algorithm primarily used for classification problems.

It estimates the probability that an observation belongs to a particular category based on its input features.

For binary classification, Logistic Regression uses the sigmoid function to convert the model's output into a probability between 0 and 1. A decision threshold is then used to determine the predicted class.

In this project, Logistic Regression is implemented to understand how classification models process data, learn patterns, predict class labels, and evaluate classification performance.

### 5.2 Project Implementation

**1. Dataset Loading and Exploration**

- Import the required Python libraries.
- Load the selected classification dataset.
- Display initial records.
- Inspect rows, columns, and data types.
- Generate statistical summaries.
- Explore the target variable and its class distribution.

**2. Data Cleaning**

- Identify missing values.
- Check duplicate records.
- Handle missing values using suitable techniques.
- Remove duplicate records where appropriate.
- Inspect categorical and numerical columns.

**3. Categorical Data Handling**

Prepare categorical features and target labels for machine learning.

Use `LabelEncoder()` where appropriate to convert categorical labels into numerical representations.

**4. Feature and Target Selection**

Separate the dataset into:

- `X` – Independent input features.
- `y` – Dependent categorical target.

**5. Train-Test Splitting**

Use `train_test_split()` to divide the dataset into training and testing sets.

**6. Feature Scaling**

Apply `StandardScaler()` where appropriate to standardize numerical features.

Feature scaling helps Logistic Regression handle numerical features with different measurement ranges.

**7. Model Building and Training**

Initialize and train the Logistic Regression model using Scikit-learn.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train, y_train)
```

**8. Model Prediction**

Generate predicted class labels using test data.

```python
y_pred = model.predict(X_test)
```

**9. Actual vs. Predicted Comparison**

Compare actual class labels with predicted class labels to understand the model's classification performance.

**10. Model Evaluation**

Evaluate the classification model using:

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1-Score

**11. Visualization**

Use appropriate plots, including a confusion matrix heatmap, to understand correct and incorrect classifications.

### 5.3 Important Python Methods and Functions

| Method / Function | Purpose |
|---|---|
| `pd.read_csv()` | Load the dataset |
| `head()` | Display initial records |
| `info()` | Inspect dataset information |
| `describe()` | Generate statistical summary |
| `isnull().sum()` | Identify missing values |
| `drop_duplicates()` | Remove duplicate records |
| `LabelEncoder()` | Encode suitable categorical labels |
| `train_test_split()` | Split training and testing data |
| `StandardScaler()` | Standardize numerical features |
| `LogisticRegression()` | Initialize classification model |
| `fit()` | Train the model |
| `predict()` | Predict class labels |
| `predict_proba()` | Estimate class probabilities |
| `accuracy_score()` | Calculate accuracy |
| `confusion_matrix()` | Generate confusion matrix |
| `classification_report()` | Generate classification metrics |

### 5.4 Classification Evaluation Metrics

| Metric | Explanation |
|---|---|
| Accuracy | Measures the proportion of correctly classified observations. |
| Precision | Measures how many predicted positive observations are actually positive. |
| Recall | Measures how many actual positive observations are correctly identified. |
| F1-Score | Harmonic mean of precision and recall. |
| Confusion Matrix | Displays correct and incorrect classification counts. |

### 5.5 Expected Project Outputs

The Logistic Regression implementation produces:

- Trained Logistic Regression model.
- Predicted class labels.
- Actual vs. predicted comparison.
- Classification accuracy.
- Confusion matrix.
- Precision, recall, and F1-score.
- Classification performance visualization.

### 5.6 Learning from Logistic Regression

This task provides practical experience in preparing classification datasets, handling categorical variables, applying feature scaling, training classification models, generating class predictions, and evaluating model performance.

---

## ⚖️ 6. Linear Regression vs. Logistic Regression

| Feature | Linear Regression | Logistic Regression |
|---|---|---|
| Problem Type | Regression | Classification |
| Target Variable | Continuous numerical | Categorical |
| Main Purpose | Predict numerical values | Predict class labels |
| Scikit-learn Model | `LinearRegression()` | `LogisticRegression()` |
| Output | Continuous value | Class label / probability |
| Function | Linear equation | Sigmoid function for binary classification |
| Evaluation | MAE, MSE, RMSE, R² | Accuracy, Precision, Recall, F1 |
| Example Application | Price prediction | Pass/fail classification |

## 🔄 7. End-to-End Machine Learning Workflow

Both assignments follow a structured machine learning process.

```text
        Problem Understanding
                 |
                 v
           Dataset Loading
                 |
                 v
       Exploratory Data Analysis
                 |
                 v
          Data Cleaning
                 |
                 v
        Data Preprocessing
                 |
                 v
        Feature and Target Split
                 |
                 v
            Train-Test Split
                 |
                 v
           Model Initialization
                 |
                 v
             Model Training
                 |
                 v
               Prediction
                 |
                 v
            Model Evaluation
                 |
                 v
       Visualization and Analysis
                 |
                 v
             Final Results
```

## 📊 8. Model Evaluation and Results

The two algorithms use different evaluation methods based on their problem types.

**Linear Regression:**

- MAE
- MSE
- RMSE
- R² Score
- Model coefficients and intercept
- Actual vs. predicted values

**Logistic Regression:**

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Actual vs. predicted labels

The numerical results should be taken from the executed notebooks. They are not stated here because the notebook outputs have not yet been verified.

## 📁 9. Repository Structure

```text
Linear-Regression-and-Logistic-Regression-Task/
│
├── Linear Regression/
│   └── Linear Regression implementation files
│
├── Logistic Regression/
│   └── Logistic Regression implementation files
│
├── Linear and Logistic regression task.zip
│
└── README.md
```

## ⚙️ 10. Installation and Setup

### Prerequisites

- Python 3.x
- Jupyter Notebook
- Git

### Step 1 – Clone the Repository

```bash
git clone https://github.com/kommusony/Linear-Regression-and-Logistic-Regression-Task.git
```

### Step 2 – Navigate to the Project Directory

```bash
cd Linear-Regression-and-Logistic-Regression-Task
```

### Step 3 – Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Step 4 – Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 5 – Execute the Projects

**Linear Regression:**

Open the `Linear Regression` folder and run its implementation notebook cell by cell.

**Logistic Regression:**

Open the `Logistic Regression` folder and run its implementation notebook cell by cell.

Ensure that the required dataset files are available in the locations expected by the notebooks.

## 💡 11. Key Concepts Practiced

- Supervised Machine Learning
- Regression and Classification
- Exploratory Data Analysis
- Data Cleaning
- Missing Value Handling
- Duplicate Detection
- Feature and Target Selection
- Categorical Encoding
- Feature Scaling
- Train-Test Split
- Linear Regression
- Logistic Regression
- Model Training and Prediction
- Regression Evaluation Metrics
- Classification Evaluation Metrics
- Model Interpretation
- Data Visualization
- New Data Prediction

## 🎓 12. Learning Outcomes

Through these two implementations, I gained practical experience in:

- Understanding the fundamentals of supervised machine learning.
- Identifying the differences between regression and classification.
- Preparing datasets for machine learning algorithms.
- Performing exploratory data analysis and data cleaning.
- Applying encoding and feature scaling techniques.
- Building Linear Regression and Logistic Regression models.
- Training models using Scikit-learn.
- Evaluating regression and classification performance.
- Interpreting coefficients, intercepts, and evaluation metrics.
- Visualizing actual and predicted results.
- Testing models with unseen data.
- Understanding the complete machine learning development workflow.

## 🚀 13. Future Enhancements

- Experiment with additional real-world datasets.
- Compare Linear Regression with Ridge and Lasso Regression.
- Compare Logistic Regression with KNN, Decision Tree, and Random Forest.
- Perform hyperparameter tuning using GridSearchCV.
- Apply cross-validation.
- Build reusable preprocessing and model pipelines.
- Save trained models using Joblib.
- Develop interactive prediction applications using Streamlit or Gradio.

## 👩‍💻 14. Author

**Sony Kommu**  
Artificial Intelligence and Machine Learning

- **GitHub:** [github.com/kommusony](https://github.com/kommusony)
- **LinkedIn:** [Sony Kommu](https://www.linkedin.com/in/kommu-sony-b02544335/)

## ⭐ 15. Acknowledgement

This project was completed as part of hands-on algorithm-based machine learning practice.

It helped strengthen my understanding of regression, classification, data preprocessing, predictive model development, and performance evaluation using Python and Scikit-learn.

---

**Learning Machine Learning Through Practical Implementation! 🚀**

If you find this repository useful, please consider giving it a ⭐.
