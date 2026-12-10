# 🌳 Decision Tree & Random Forest – Machine Learning Projects

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![Algorithms](https://img.shields.io/badge/Algorithms-Decision%20Tree%20%7C%20Random%20Forest-success)

**Programming Language:** Python  
**Libraries:** Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn  
**Algorithms:** Decision Tree Regressor | Random Forest Classifier  
**Datasets:** Housing Price Dataset | Iris Dataset  
**Techniques:** Data Preprocessing | Exploratory Data Analysis | Train-Test Split | Model Training | Prediction | Model Evaluation | Data Visualization  
**Environment:** Jupyter Notebook

---

## 📌 1. Project Overview

This repository contains practical implementations of two tree-based supervised machine learning algorithms: **Decision Tree** and **Random Forest**.

The project demonstrates two different machine learning applications using separate datasets:

1. **Housing Price Prediction using Decision Tree Regressor:** A regression task that uses housing data to predict continuous numerical values.
2. **Iris Flower Classification using Random Forest Classifier:** A classification task that uses the Iris dataset to classify flower observations into their respective species.

The main objective is to understand how decision tree-based algorithms learn patterns from data, make predictions, and evaluate model performance.

Both implementations follow a structured machine learning workflow, including dataset exploration, preprocessing, model training, prediction, evaluation, and visualization.

## 🎯 2. Project Objectives

- Understand tree-based supervised machine learning algorithms.
- Implement Decision Tree Regression for housing price prediction.
- Implement Random Forest Classification for Iris flower classification.
- Understand the difference between regression and classification.
- Perform exploratory data analysis (EDA).
- Explore dataset features and target variables.
- Prepare datasets for model training.
- Split data into training and testing sets.
- Train machine learning models using Scikit-learn.
- Generate predictions using trained models.
- Evaluate regression and classification performance.
- Visualize model results.
- Understand how decision trees and ensemble learning work.

## 🛠️ 3. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Jupyter Notebook |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Regression Algorithm | Decision Tree Regressor |
| Classification Algorithm | Random Forest Classifier |
| Dataset Format | Excel (`.xls`) |
| Version Control | Git and GitHub |

### Python Libraries

| Library | Purpose |
|---|---|
| Pandas | Loading, exploring, and manipulating datasets |
| NumPy | Numerical calculations and array operations |
| Matplotlib | Creating data visualizations |
| Seaborn | Statistical plots and heatmaps |
| Scikit-learn | Model building, training, prediction, and evaluation |

---

# 🌳 4. Project 1 – Housing Price Prediction Using Decision Tree Regressor

![Decision Tree](https://img.shields.io/badge/Algorithm-Decision%20Tree%20Regressor-success)
![Regression](https://img.shields.io/badge/Problem-Regression-blue)

**Dataset:** `housing_price_dataset.xls`  
**Notebook:** `Decision Tree Regressor (1).ipynb`  
**Problem Type:** Supervised Regression  
**Model:** `DecisionTreeRegressor()`

### 4.1 Project Description

Decision Tree Regression is a supervised machine learning technique used to predict continuous numerical values.

A Decision Tree Regressor divides the dataset into smaller groups based on feature conditions. It creates a tree-like structure containing decision nodes and leaf nodes.

The model learns decision rules from training data and uses those rules to predict numerical values for unseen observations.

In this project, the Decision Tree Regressor is implemented using a housing price dataset to understand how tree-based regression can be applied to a numerical prediction problem.

### 4.2 How Decision Tree Regression Works

The algorithm follows a sequence of decisions based on input features.

- The root node represents the initial dataset.
- Internal nodes represent feature-based splitting conditions.
- Branches represent the outcomes of those conditions.
- Leaf nodes provide the final predicted numerical values.

The algorithm selects splits that reduce prediction error according to its chosen splitting criterion.

### 4.3 Implementation Workflow

**Step 1 – Import Required Libraries**

Import Pandas, NumPy, Matplotlib, Seaborn, and the required Scikit-learn modules.

**Step 2 – Load the Housing Dataset**

Load `housing_price_dataset.xls` using Pandas.

**Step 3 – Explore the Dataset**

- Display initial records.
- Check the number of rows and columns.
- Inspect column names and data types.
- Generate descriptive statistics.
- Check missing values and duplicate records.

**Step 4 – Data Preprocessing**

- Handle missing values if present.
- Remove duplicate records if required.
- Prepare independent features.
- Identify the numerical target variable.
- Convert or encode data where necessary.

**Step 5 – Feature and Target Selection**

Separate the dataset into:

- `X` – Independent input features.
- `y` – Housing price target variable.

**Step 6 – Train-Test Split**

Divide the dataset into training and testing sets using `train_test_split()`.

**Step 7 – Model Initialization**

Create a Decision Tree Regressor using Scikit-learn.

```python
from sklearn.tree import DecisionTreeRegressor

model = DecisionTreeRegressor(random_state=42)
```

**Step 8 – Model Training**

Train the model using the training dataset.

```python
model.fit(X_train, y_train)
```

**Step 9 – Prediction**

Generate housing price predictions using the testing dataset.

```python
y_pred = model.predict(X_test)
```

**Step 10 – Model Evaluation**

Evaluate regression performance using suitable regression metrics.

**Step 11 – Visualization**

Compare actual and predicted housing price values using appropriate plots.

### 4.4 Important Methods and Functions

| Method / Function | Purpose |
|---|---|
| `pd.read_excel()` | Load Excel dataset |
| `head()` | Display initial records |
| `info()` | Inspect dataset structure |
| `describe()` | Generate statistical summary |
| `isnull().sum()` | Identify missing values |
| `drop_duplicates()` | Remove duplicate records |
| `train_test_split()` | Divide training and testing data |
| `DecisionTreeRegressor()` | Initialize regression model |
| `fit()` | Train the model |
| `predict()` | Generate numerical predictions |
| `mean_absolute_error()` | Calculate MAE |
| `mean_squared_error()` | Calculate MSE |
| `r2_score()` | Calculate R² Score |

### 4.5 Regression Evaluation Metrics

| Metric | Description |
|---|---|
| MAE | Measures the average absolute prediction error. |
| MSE | Measures the average squared prediction error. |
| RMSE | Represents prediction error in the target variable's original unit. |
| R² Score | Measures how much variation in the target is explained by the model. |

### 4.6 Project Outcome

This task demonstrates how a Decision Tree Regressor can learn decision rules from housing data and generate numerical predictions.

The implementation focuses on understanding tree-based regression, prediction errors, and regression model evaluation.

---

# 🌲 5. Project 2 – Iris Flower Classification Using Random Forest Classifier

![Random Forest](https://img.shields.io/badge/Algorithm-Random%20Forest%20Classifier-blueviolet)
![Classification](https://img.shields.io/badge/Problem-Classification-success)

**Dataset:** `iris_dataset.xls`  
**Notebook:** `Random Forest Classifier (1).ipynb`  
**Problem Type:** Supervised Classification  
**Model:** `RandomForestClassifier()`

### 5.1 Project Description

Random Forest is a supervised machine learning algorithm based on ensemble learning.

It combines multiple Decision Trees to improve prediction performance and reduce the limitations of relying on a single tree.

Each tree contributes to the final prediction. For classification, the Random Forest model generally uses majority voting among the individual trees.

In this project, the Random Forest Classifier is implemented using the Iris dataset to classify flower observations into their respective species.

### 5.2 Understanding the Iris Dataset

The Iris dataset is a well-known classification dataset used in machine learning.

It contains measurements of iris flowers and their corresponding species labels.

The commonly used Iris dataset includes four numerical measurements:

| Feature | Description |
|---|---|
| Sepal Length | Length of the sepal |
| Sepal Width | Width of the sepal |
| Petal Length | Length of the petal |
| Petal Width | Width of the petal |

**Classification Target:**

The standard Iris dataset contains three flower species:

- Setosa
- Versicolor
- Virginica

The classifier learns patterns from flower measurements to predict the corresponding species.

### 5.3 How Random Forest Works

Random Forest combines multiple decision trees to make a final prediction.

Its general process includes:

1. Creating multiple training samples through bootstrap sampling.
2. Building individual decision trees using randomly selected features.
3. Generating predictions from each tree.
4. Combining predictions through majority voting for classification.
5. Producing the final predicted class.

This ensemble approach can provide more stable predictions than relying on a single decision tree.

### 5.4 Implementation Workflow

**Step 1 – Import Required Libraries**

Import Pandas, NumPy, Matplotlib, Seaborn, and the required Scikit-learn modules.

**Step 2 – Load the Iris Dataset**

Load `iris_dataset.xls` using Pandas.

**Step 3 – Explore the Dataset**

- Display the first few records.
- Inspect dataset dimensions.
- Check column names and data types.
- Generate statistical summaries.
- Identify missing values and duplicate records.
- Explore the distribution of flower species.

**Step 4 – Data Preprocessing**

- Check and handle missing values if present.
- Remove duplicates where appropriate.
- Separate numerical features and classification labels.
- Encode categorical target labels if necessary.

**Step 5 – Feature and Target Selection**

Separate the dataset into:

- `X` – Flower measurement features.
- `y` – Flower species target.

**Step 6 – Train-Test Split**

Divide the dataset into training and testing sets using `train_test_split()`.

**Step 7 – Model Initialization**

Create a Random Forest Classifier.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)
```

**Step 8 – Model Training**

Train the classifier using the training data.

```python
model.fit(X_train, y_train)
```

**Step 9 – Prediction**

Generate predicted flower species using the testing dataset.

```python
y_pred = model.predict(X_test)
```

**Step 10 – Model Evaluation**

Evaluate classification performance using accuracy, confusion matrix, precision, recall, and F1-score.

**Step 11 – Visualization**

Visualize classification performance using a confusion matrix heatmap and other suitable plots.

### 5.5 Important Methods and Functions

| Method / Function | Purpose |
|---|---|
| `pd.read_excel()` | Load Excel dataset |
| `head()` | Display initial records |
| `info()` | Inspect dataset structure |
| `describe()` | Generate statistical summary |
| `isnull().sum()` | Identify missing values |
| `drop_duplicates()` | Remove duplicate records |
| `train_test_split()` | Divide training and testing data |
| `RandomForestClassifier()` | Initialize classification model |
| `fit()` | Train the model |
| `predict()` | Predict flower species |
| `accuracy_score()` | Calculate classification accuracy |
| `confusion_matrix()` | Generate confusion matrix |
| `classification_report()` | Generate precision, recall, and F1-score |

### 5.6 Classification Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified observations. |
| Precision | Measures the correctness of positive predictions for a class. |
| Recall | Measures how many actual observations of a class are correctly identified. |
| F1-Score | Harmonic mean of precision and recall. |
| Confusion Matrix | Displays correct and incorrect classification counts by class. |

### 5.7 Project Outcome

This task demonstrates how an ensemble of decision trees can classify Iris flower observations using their numerical measurements.

The implementation focuses on understanding ensemble learning, multi-class classification, prediction, and classification model evaluation.

---

## ⚖️ 6. Decision Tree vs. Random Forest

| Feature | Decision Tree | Random Forest |
|---|---|---|
| Algorithm Type | Tree-based learning | Ensemble learning |
| Model Structure | Single decision tree | Multiple decision trees |
| Prediction | Based on one tree | Combined tree predictions |
| Main Advantage | Easy to understand and interpret | Combines multiple trees for more stable predictions |
| Potential Limitation | Can overfit training data | More computationally expensive |
| Application in This Project | Housing Price Regression | Iris Flower Classification |
| Scikit-learn Class | `DecisionTreeRegressor` | `RandomForestClassifier` |

## 🔄 7. Overall Machine Learning Workflow

Both projects follow the general machine learning lifecycle:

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

## 📊 8. Results and Model Evaluation

The two implementations use different evaluation metrics because they solve different types of problems.

### Decision Tree Regressor

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Actual vs. predicted numerical values

### Random Forest Classifier

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Actual vs. predicted class labels

**Note:** Actual model scores should be added from the executed notebook outputs. No numerical performance results are assumed in this README.

## 📁 9. Repository Structure

```text
Decision-Tree-and-Random-Forest-Task/
│
├── Decision Tree/
│
├── Random Forest/
│
├── Decision Tree Regressor (1).ipynb
│
├── Random Forest Classifier (1).ipynb
│
├── housing_price_dataset.xls
│
├── iris_dataset.xls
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
git clone https://github.com/kommusony/Decision-Tree-and-Random-Forest-Task.git
```

### Step 2 – Navigate to the Project Folder

```bash
cd Decision-Tree-and-Random-Forest-Task
```

### Step 3 – Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xlrd jupyter
```

### Step 4 – Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 5 – Run the Projects

**For Decision Tree Regression:**

Open `Decision Tree Regressor (1).ipynb` and execute the notebook cells sequentially.

**For Random Forest Classification:**

Open `Random Forest Classifier (1).ipynb` and execute the notebook cells sequentially.

Ensure the corresponding Excel dataset files are available in the paths expected by the notebooks.

## 💡 11. Key Concepts Practiced

- Supervised Machine Learning
- Regression and Classification
- Decision Tree Algorithms
- Ensemble Learning
- Random Forest Algorithm
- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature and Target Selection
- Train-Test Split
- Model Training and Prediction
- Regression Evaluation Metrics
- Classification Evaluation Metrics
- Confusion Matrix
- Data Visualization
- Model Interpretation

## 🎓 12. Learning Outcomes

Through these implementations, I gained practical experience in:

- Understanding tree-based machine learning algorithms.
- Building a Decision Tree Regressor for numerical prediction.
- Building a Random Forest Classifier for multi-class classification.
- Understanding the working principles of ensemble learning.
- Loading and exploring Excel datasets using Pandas.
- Preparing data for machine learning.
- Training and testing models using Scikit-learn.
- Evaluating regression and classification models.
- Interpreting model predictions and evaluation results.
- Understanding the end-to-end machine learning workflow.

## 🚀 13. Future Enhancements

- Implement Decision Tree Classification.
- Implement Random Forest Regression.
- Compare Decision Tree and Random Forest performance on the same datasets.
- Experiment with different tree depths and model parameters.
- Perform hyperparameter tuning using GridSearchCV.
- Apply cross-validation.
- Analyze feature importance.
- Save trained models using Joblib.
- Build interactive prediction applications using Streamlit or Gradio.

## 👩‍💻 14. Author

**Sony Kommu**  
Artificial Intelligence and Machine Learning

- **GitHub:** [github.com/kommusony](https://github.com/kommusony)
- **LinkedIn:** [Sony Kommu](https://www.linkedin.com/in/kommu-sony-b02544335/)

## ⭐ 15. Acknowledgement

This project was completed as part of hands-on machine learning and algorithm-based practice.

It helped strengthen my understanding of tree-based algorithms, ensemble learning, regression, classification, data preprocessing, model training, and performance evaluation using Python and Scikit-learn.

---

**Learning Machine Learning Through Practical Implementation! 🚀**

If you find this repository useful, please consider giving it a ⭐.
