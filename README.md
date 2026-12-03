
# Student Exam Performance Indicator

An end-to-end Machine Learning regression project that predicts students' Mathematics scores (0–100) based on demographic attributes, socioeconomic indicators, test preparation status, and Reading and Writing scores.

## Project Overview

The project implements a complete ML workflow, from data ingestion and preprocessing to model training, evaluation, and deployment through a Flask web application.

### Key Highlights
- Performed Exploratory Data Analysis (EDA) to identify patterns in student performance.
- Built a modular data ingestion and transformation pipeline.
- Implemented numerical and categorical preprocessing using Scikit-learn's `ColumnTransformer`.
- Trained and compared multiple regression algorithms.
- Used `GridSearchCV` with 3-fold cross-validation for hyperparameter tuning.
- Implemented custom logging, exception handling, and model serialization.
- Developed a Flask web application for real-time score predictions.

## Dataset

**Source:** [Students Performance in Exams – Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

- 1,000 records
- 8 columns
- 5 categorical features
- 2 numerical input features
- 1 target variable (`math_score`)
- No missing values or duplicate records

## Exploratory Data Analysis

Some key observations from the analysis:

- Mathematics had the lowest average score among the three subjects.
- Female students had higher overall average scores, while male students had higher average Mathematics scores.
- Students with standard lunch recorded higher average scores.
- Completing the test preparation course was associated with better academic performance.

## Project Structure

```text
mlproject/
├── artifacts/
│   ├── data.csv
│   ├── train.csv
│   ├── test.csv
│   ├── preprocessor.pkl
│   └── model.pkl
├── logs/
├── notebook/
│   ├── 1 . EDA STUDENT PERFORMANCE .ipynb
│   └── 2. MODEL TRAINING.ipynb
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   └── predict_pipeline.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── templates/
│   ├── index.html
│   └── home.html
├── app.py
├── requirements.txt
└── setup.py
```

## Model Performance

Evaluated multiple regression algorithms on an 80:20 train-test split.

| Model | R² Score | RMSE | MAE |
|---|---:|---:|---:|
| Ridge Regression | **0.8806** | **5.3904** | **4.2111** |
| Linear Regression | 0.8804 | 5.3940 | 4.2148 |
| CatBoost | 0.8516 | 6.0086 | 4.6125 |
| Random Forest | 0.8499 | 6.0445 | 4.7018 |
| AdaBoost | 0.8428 | 6.1848 | 4.8073 |
| XGBoost | 0.8278 | 6.4733 | 5.0577 |
| Lasso | 0.8253 | 6.5197 | 5.1579 |
| KNN | 0.7822 | 7.2802 | 5.6390 |
| Decision Tree | 0.7339 | 8.0470 | 6.3750 |

**Best Benchmark Model:** Ridge Regression

- R² Score: 0.8806
- RMSE: 5.3904
- MAE: 4.2111

## Tech Stack

- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost, CatBoost
- **Model Optimization:** GridSearchCV
- **Serialization:** Dill
- **Web Framework:** Flask
- **Frontend:** HTML, Jinja2


## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Bandana210/Student_Performance_ML.git
cd Student_Performance_ML
```

### 2. Create and Activate Virtual Environment

```powershell
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Training Pipeline

Ensure the dataset is available at `notebook/data/stud.csv`, then execute:

```bash
python -m src.components.data_ingestion
```

This runs the complete pipeline:

- Data ingestion and train-test splitting.
- Feature preprocessing and transformation.
- Model training and hyperparameter tuning.
- Model evaluation and artifact generation.

The trained model and preprocessor are saved in the `artifacts/` directory.

### 5. Launch the Flask Application

```bash
python app.py
```

Open your browser and navigate to:

**Home Page:** http://127.0.0.1:5000/

**Prediction Page:** http://127.0.0.1:5000/predictdata

Enter the required student information and academic scores to generate a Mathematics score prediction.

### Note

Model artifacts (`model.pkl` and `preprocessor.pkl`) are generated during training. Run the training pipeline before starting the application if these files are not already available.


## Learning Resources & Acknowledgement

This project was initially developed by following a YouTube tutorial. The tutorial provided the foundation for understanding the end-to-end machine learning project structure, modular pipeline implementation, and Flask integration.

I used the project as a learning exercise to understand the individual components, experiment with the workflow, and strengthen my practical understanding of machine learning development.


