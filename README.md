# Diabetes Prediction App

## Project Overview

This project is a machine learning web application that predicts whether a patient is likely to have diabetes based on medical input features.

The model is trained using the Pima Indians Diabetes Dataset. The project includes data cleaning, preprocessing, model training, evaluation, visualization graphs, and an interactive Streamlit web application.

---

## Dataset

Dataset used:

Pima Indians Diabetes Database  
https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

The dataset contains the following columns:

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age
- Outcome

The target column is:

```text
Outcome
```

Where:

```text
0 = No Diabetes
1 = Diabetes
```

Due to file size and licensing, the dataset is not included in this repository.

Download it from Kaggle and place it inside:

```text
data/diabetes.csv
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## Machine Learning Workflow

1. Load diabetes dataset
2. Handle invalid zero values in medical columns
3. Split data into training and testing sets
4. Scale numerical features
5. Train Logistic Regression model
6. Evaluate model performance
7. Save trained model
8. Save metrics and visualization graphs
9. Build Streamlit prediction app

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

Evaluation graphs are saved in:

```text
visualizations/
```

Metrics are saved in:

```text
reports/metrics.json
```

---

## Project Structure

```text
diabetes-prediction-app/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── diabetes.csv
│
├── models/
│   └── diabetes_model.joblib
│
├── reports/
│   └── metrics.json
│
├── visualizations/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── model_metrics.png
│
└── src/
    ├── __init__.py
    └── train_model.py
```

---

## How to Run the Project

### 1. Install dependencies

```bash
python3.11 -m pip install -r requirements.txt
```

### 2. Add dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

Place the CSV file here:

```text
data/diabetes.csv
```

### 3. Train the model

```bash
python3.11 src/train_model.py
```

This creates:

```text
models/diabetes_model.joblib
reports/metrics.json
visualizations/class_distribution.png
visualizations/correlation_heatmap.png
visualizations/confusion_matrix.png
visualizations/roc_curve.png
visualizations/model_metrics.png
```

### 4. Run the Streamlit app

```bash
python3.11 -m streamlit run app.py
```

Open the local URL shown in the terminal.

Usually:

```text
http://localhost:8501
```

---

## Example Input

```text
Pregnancies: 2
Glucose: 130
BloodPressure: 75
SkinThickness: 25
Insulin: 100
BMI: 28.5
DiabetesPedigreeFunction: 0.6
Age: 35
```

Example output:

```text
Low Diabetes Risk
Confidence: 76%
```

---

## Future Improvements

- Add Random Forest and XGBoost model comparison
- Add feature importance graph
- Deploy app on Streamlit Cloud
- Add batch prediction using CSV upload
- Add user-friendly health risk explanation
- Improve model with hyperparameter tuning

---

## Author

Hamzah Jawad