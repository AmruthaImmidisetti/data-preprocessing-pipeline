# Data Preprocessing Pipeline with Python and Pandas

## Project Overview

This project implements a complete data preprocessing pipeline using Python, Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

The **UCI Adult Income Dataset** is used as the raw dataset. The objective is to transform the raw dataset into a clean, structured, machine-readable dataset suitable for downstream machine learning workflows.

The preprocessing pipeline addresses:

* Data exploration and quality assessment
* Duplicate detection and removal
* Missing value handling
* Outlier detection and treatment using the IQR method
* Categorical variable encoding
* Numerical feature scaling
* Data quality validation
* Before-and-after visualizations
* Export of the final cleaned dataset

---

## Project Objective

The main objective of this project is to build a robust and repeatable data preprocessing pipeline that converts raw, inconsistent data into a clean dataset suitable for machine learning.

The pipeline follows the sequence:

**Data Ingestion → EDA → Duplicate Removal → Missing Value Handling → Outlier Treatment → Encoding → Scaling → Validation → Export**

---

## Dataset

The project uses the **UCI Adult Income Dataset**.

The raw dataset file used in this project is:

```text
data/adult.data
```

The dataset contains demographic and employment-related attributes along with the `income` target variable.

The target variable contains two classes:

* `<=50K`
* `>50K`

For machine learning purposes, the target was converted to:

* `0` → `<=50K`
* `1` → `>50K`

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

---

## Project Structure

```text
Data-Preprocessing-Pipeline/
│
├── data/
│   ├── adult.data
│   └── cleaned_dataset.csv
│
├── notebooks/
│   └── data_preprocessing.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Preprocessing Pipeline

## 1. Data Ingestion

The raw dataset is loaded using Pandas `read_csv()` with a relative file path.

The dataset does not contain column headers, so the appropriate column names are assigned during loading.

Missing values represented by `?` are interpreted as null values during data ingestion.

A relative path is used so that the notebook does not depend on a specific local computer path.

---

## 2. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the structure and quality of the raw dataset.

The following checks were performed:

* Dataset shape
* First few records
* Column names
* Data types
* Statistical summary
* Missing values
* Duplicate records
* Numerical columns
* Categorical columns

A missing-value heatmap was also generated to visually inspect the distribution of missing observations.

EDA was used as the diagnostic stage before applying preprocessing transformations.

---

## 3. Duplicate Removal

Exact duplicate rows were identified using:

```python
df.duplicated()
```

The duplicate records were removed using:

```python
df.drop_duplicates()
```

The dataset shape was checked before and after duplicate removal to verify the transformation.

Removing exact duplicates prevents repeated observations from having an unnecessary influence on statistical analysis and downstream machine learning.

---

## 4. Missing Value Handling

Missing values were handled separately for numerical and categorical features.

### Numerical Features

Median imputation was used for numerical missing values.

The median was selected because it is less sensitive to extreme observations than the mean and is therefore more robust for skewed numerical distributions.

Scikit-learn's `SimpleImputer` was used to implement the numerical imputation.

### Categorical Features

The most frequent category was used to replace missing categorical values.

This approach preserves the categorical nature of the variables while providing a simple and consistent replacement strategy.

After imputation, the dataset was checked to verify that no missing values remained.

---

## 5. Outlier Detection and Treatment

The Interquartile Range (IQR) method was used to detect outliers in the `capital-gain` feature.

The following statistical values were calculated:

* First quartile (Q1)
* Third quartile (Q3)
* Interquartile Range (IQR)
* Lower IQR boundary
* Upper IQR boundary

The IQR boundaries were calculated using:

```text
Lower Bound = Q1 - 1.5 × IQR
Upper Bound = Q3 + 1.5 × IQR
```

Values outside these boundaries were considered potential outliers.

### Outlier Treatment

Instead of deleting the affected observations, IQR capping was applied.

Values below the lower boundary were replaced with the lower boundary, while values above the upper boundary were replaced with the upper boundary.

Capping was selected because it reduces the influence of extreme values while preserving the original observations.

Before-and-after boxplots were generated to demonstrate the effect of the treatment.

---

## 6. Categorical Encoding

Categorical features were converted into numerical representations so that machine learning algorithms can process them.

### One-Hot Encoding

One-hot encoding was applied to nominal categorical features:

* `workclass`
* `marital-status`
* `occupation`
* `relationship`
* `race`
* `native-country`

`drop_first=True` was used to avoid redundant dummy variables.

### Binary Encoding

The `sex` feature was converted into:

```text
Female → 0
Male   → 1
```

The target variable `income` was also converted into:

```text
<=50K → 0
>50K  → 1
```

### Education

The dataset contains both `education` and `education-num`.

Since `education-num` already provides a numerical representation of education level, the original text-based `education` column was removed to avoid redundant information.

After encoding, the dataset was checked to ensure that no object/string columns remained.

---

## 7. Feature Scaling

Min-Max Scaling was applied to the following numerical features:

* `age`
* `fnlwgt`
* `education-num`
* `capital-gain`
* `capital-loss`
* `hours-per-week`

Scikit-learn's `MinMaxScaler` was used.

Min-Max scaling transforms the selected numerical features to a common range between **0 and 1**.

Scaling was performed after outlier treatment because extreme values can negatively affect the scaling process.

The binary `income` target variable was not scaled because it represents class labels.

A before-and-after histogram of the `age` feature was generated to demonstrate the effect of scaling.

---

## 8. Final Data Validation

After all preprocessing operations, the final dataset was validated programmatically.

The following checks were performed:

* Missing value check
* Duplicate row check
* Remaining object-column check
* Scaled feature range check
* Dataset shape check
* Data type verification

The final validation confirms that the cleaned dataset contains no remaining missing values or duplicate records and that the selected numerical features are within the expected Min-Max range.

---

## 9. Visual Data Quality Proof

Before-and-after visualizations were generated to demonstrate the effectiveness of the preprocessing operations.

### Outlier Treatment

A boxplot comparison of `capital-gain` was generated before and after IQR capping.

This demonstrates that extreme values were limited to the calculated IQR boundaries.

### Feature Scaling

A histogram comparison of `age` was generated before and after Min-Max scaling.

This demonstrates that the feature was transformed to a common numerical range while retaining its overall distribution pattern.

---

# Output

The final cleaned dataset is generated as:

```text
data/cleaned_dataset.csv
```

The notebook also reloads the exported CSV and validates the generated file to ensure that the preprocessing results were successfully preserved.

---

# How to Run the Project

## 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate into the project directory:

```bash
cd Data-Preprocessing-Pipeline
```

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

## 3. Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## 4. Open the Jupyter Notebook

Open the project in VS Code or Jupyter Notebook.

Navigate to:

```text
notebooks/data_preprocessing.ipynb
```

Select the appropriate Python kernel and execute the notebook from top to bottom.

The notebook should execute sequentially without errors.

## 5. Generated Output

After successful execution, the cleaned dataset will be generated at:

```text
data/cleaned_dataset.csv
```

---

# Key Findings

The preprocessing pipeline successfully addresses the major data quality dimensions:

| Data Quality Issue            | Preprocessing Technique         |
| ----------------------------- | ------------------------------- |
| Missing numerical values      | Median Imputation               |
| Missing categorical values    | Most-Frequent Imputation        |
| Duplicate records             | Duplicate Detection and Removal |
| Extreme numerical values      | IQR-based Capping               |
| Nominal categorical variables | One-Hot Encoding                |
| Binary categorical variables  | Binary Encoding                 |
| Different numerical scales    | Min-Max Scaling                 |
| Data quality verification     | Programmatic Validation         |
| Transformation verification   | Before/After Visualizations     |

---

# Conclusion

This project demonstrates a complete data preprocessing workflow for preparing a raw dataset for machine learning.

The pipeline systematically handles missing values, duplicate records, outliers, categorical variables, and numerical feature scaling. Visualizations and programmatic validation are used to verify the effectiveness of the transformations.

The resulting `cleaned_dataset.csv` provides a structured and machine-readable dataset that can be used as input for subsequent machine learning tasks.

---

# Author

**Amrutha Varshini Immidisetti**

Data Science / Machine Learning Project
