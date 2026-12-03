# Big Data Product Categorization

A Big Data project that uses **Apache Spark (PySpark), Natural Language Processing (NLP), and Machine Learning** to automatically categorize products based on their titles and information.

## Project Overview

Product categorization is the process of assigning products to the appropriate categories based on their textual descriptions.

This project uses a large product dataset to build a machine learning pipeline that predicts product categories and provides an interactive dashboard for exploring the data and testing predictions.

## Technologies Used

- Python
- Apache Spark (PySpark)
- Natural Language Processing (NLP)
- Machine Learning
- Pandas
- Streamlit
- Plotly

## Dataset

The dataset is built from the **item metadata** of the Hugging Face dataset
**`McAuley-Lab/Amazon-Reviews-2023`** (product title, store, manufacturer, brand and the
hierarchical `categories`). It is NOT the review text.

`download_data.py` streams the metadata of several Amazon categories, keeps only the fields we need,
removes duplicates and writes:

- `data/train.parquet` (about 80%)
- `data/validation.parquet` (about 20%, split by a hash of the product text so identical products never appear in both)

The requirement is **at least 5,000,000 records**. The script prints the final total and warns if it is lower.
Default: 9 categories, up to 700,000 valid products from each. Raise `--cap` or add categories if you need more.

```powershell
python download_data.py
python download_data.py --cap 900000
python download_data.py --categories Home_and_Kitchen Automotive Electronics --cap 2000000
```

The data files are large and are ignored by git: every team member rebuilds them with `download_data.py`.

## Project Structure

```text
BigData_Project/
│
├── data/
│   ├── train.parquet
│   └── validation.parquet
│
├── models/
│   └── product_classifier/
│
├── 01_data_understanding.py
├── 02_spark_test.py
├── 03_spark_data_loading.py
├── 04_spark_preprocessing.py
├── 05_spark_eda.py
├── 06_spark_ml.py
│
├── app.py
├── download_data.py
├── category_distribution.csv
├── requirements.txt
└── .gitignore
```

## Model Performance

After training, the real accuracy is printed by `06_spark_ml.py` and saved to `models/metrics.json`
(the dashboard reads it from there).

The trained Spark model is saved in:

```text
models/product_classifier/
```

## Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/muhabosama41/BigData-Product-Categorization.git
cd BigData-Product-Categorization
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& .\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Java and Hadoop Configuration (Windows)

PySpark requires Java. Install a compatible JDK and make sure Java is available in your system PATH.

For local Windows Spark execution, configure Hadoop and `winutils.exe`.

If Hadoop is stored inside the project directory as:

```text
hadoop-3.5.0\hadoop-3.5.0
```

Run these commands in PowerShell:

```powershell
$env:HADOOP_HOME = "$PWD\hadoop-3.5.0\hadoop-3.5.0"
$env:PATH = "$env:HADOOP_HOME\bin;$env:PATH"
$env:PYSPARK_PYTHON = "$PWD\.venv\Scripts\python.exe"
$env:PYSPARK_DRIVER_PYTHON = "$PWD\.venv\Scripts\python.exe"
```

Make sure `winutils.exe` exists inside the Hadoop `bin` directory.

**Note:** These environment variables apply only to the current PowerShell session. Hadoop is excluded from this repository, so each team member using Windows must configure it locally.

## Running the Project

Run the scripts from the project root directory and in the following order.

### Step 0: Download and Build the Dataset

```powershell
python download_data.py
```

### Step 1: Understand the Dataset

```powershell
python 01_data_understanding.py
```

### Step 2: Test Spark

```powershell
python 02_spark_test.py
```

### Step 3: Load the Dataset

```powershell
python 03_spark_data_loading.py
```

### Step 4: Preprocess the Data

```powershell
python 04_spark_preprocessing.py
```

This step generates:

```text
processed_data_test.parquet
```

This generated file is required by the EDA script and dashboard. It is not included in the repository because it can be recreated using the preprocessing script.

### Step 5: Exploratory Data Analysis

```powershell
python 05_spark_eda.py
```

### Step 6: Machine Learning

```powershell
python 06_spark_ml.py
```

For a quick trial on 5% of the data first (training on millions of rows takes a long time):

```powershell
$env:TRAIN_SAMPLE = "0.05"
python 06_spark_ml.py
Remove-Item Env:TRAIN_SAMPLE
```

The trained model is stored in the `models/product_classifier/` directory.

## Running the Dashboard

After completing preprocessing, start the Streamlit application:

```powershell
streamlit run app.py
```

The dashboard provides an interactive interface for exploring product data and using the trained model to predict product categories.

## Important Notes

- Run commands from the project root directory.
- Make sure the virtual environment is activated.
- Java and Hadoop must be configured correctly for local Spark execution on Windows.
- Run preprocessing before opening the dashboard.
- Do not delete the `models/product_classifier/` directory if you want to use the saved model without retraining.
- The `data/` directory contains the downloaded dataset files.

## Team Project

This project was developed as part of a Big Data course project, demonstrating how distributed data processing and machine learning can be applied to real-world product categorization.
