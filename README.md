# 🇱🇰 Sri Lanka Road Accident Severity Prediction

A machine learning project that analyses Sri Lankan road accident data and predicts accident severity as **Minor**, **Serious**, or **Fatal**. The project includes data exploration, preprocessing, feature engineering, unsupervised analysis, supervised model comparison, hyperparameter tuning, and an interactive Streamlit application.

**Author:** Ruwin Kaushalya

---

## 📌 Project Overview

Road accidents are an important public-safety concern. This project explores accident-related information and applies machine learning techniques to identify patterns associated with accident severity.

The project provides:

- Exploratory Data Analysis (EDA) of road accident data.
- Data cleaning, preprocessing, and feature engineering.
- Visual analysis of accident patterns and contributing factors.
- PCA and K-Means clustering for exploratory unsupervised analysis.
- Comparison of multiple supervised machine learning algorithms.
- Random Forest hyperparameter tuning using GridSearchCV.
- Saved model artifacts for reuse.
- A Streamlit web application for interactive severity prediction.

The application is an educational and analytical prototype. Predictions should not be used as the sole basis for emergency response, policing, insurance, or other safety-critical decisions.

## 🎯 Prediction Classes

The application maps the model output to the following severity labels:

| Class | Meaning |
|---|---|
| Minor | Minor accident |
| Serious | Serious accident |
| Fatal | Fatal accident |

The notebook's saved metadata records the encoded classes as `0`, `1`, and `2`. The application maps these to Minor, Serious, and Fatal respectively.

## 🧰 Technologies Used

- **Language:** Python
- **Data analysis:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Machine learning:** Scikit-learn
- **Model persistence:** Joblib
- **Web application:** Streamlit
- **Development:** Jupyter Notebook

## 📂 Project Structure

The repository is expected to contain the following main files and folders:

```text
road-accident-severity-prediction/
│
├── app.py
├── SL_Accident_Severity_FINAL_UPDATED_Notebook(1).ipynb
│
├── model/
│   ├── best_model.pkl
│   ├── rf_model.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── target_encoder.pkl
│   ├── feature_names.pkl
│   ├── model_name.pkl
│   ├── results_df.pkl
│   └── model_metadata.json
│
├── accident_prediction_india.csv
├── sl_accident_final.csv
├── roadaccidentdatabyseverityofinjuries2010.csv
├── road_accident_data_by_severity_of_injuries_2011.csv
├── road_accident_data_by_severity_of_injuries_2012.csv
├── road_accident_data_by_vehicle_type_2010.csv
├── road_accident_data_by_vehicle_type_2011_0.xls
├── road_accident_data_by_vehicle_type_2012.csv
│
├── chart_01_severity_distribution.png
├── chart_02_dataset_preview.png
├── chart_02_dataset_summary.png
├── chart_02_missing_values.png
├── chart_03_missing_values.png
├── chart_04_dataset_preview.png
├── chart_04_outliers.png
├── chart_05_severity_by_district.png
├── chart_06_severity_by_time.png
├── chart_07_severity_by_vehicle_type.png
├── chart_08_severity_by_road_surface.png
├── chart_09_severity_by_weather.png
├── chart_10_driver_age_vs_severity.png
├── chart_11_correlation.png
├── chart_12_feature_importance.png
├── chart_13_pca.png
├── chart_14_kmeans.png
├── chart_15_model_comparison.png
├── chart_16_confusion_matrices.png
├── chart_17_classification_report.png
├── chart_18_roc_auc.png
└── chart_19_gridsearch.png
```

Only include files that you have permission to redistribute. Large source CSV files may need to be stored separately rather than committed to GitHub.

## 🔄 Machine Learning Workflow

### 1. Dataset Loading

The notebook uses `sl_accident_final.csv` as the dataset recorded in the saved model metadata. Other accident-related CSV and Excel files are also present in the project folder.

### 2. Exploratory Data Analysis

The notebook explores accident severity and relationships with variables such as:

- District
- Road type
- Time of day and day of week
- Weather and light conditions
- Vehicle type
- Road surface
- Driver age and gender
- Number of vehicles and casualties
- Speed limit

### 3. Preprocessing and Feature Engineering

The notebook uses label encoding and feature scaling. It also creates additional features, including:

- Year, month, hour, and time period
- Weekend indicator
- Driver age group
- Weather and road-surface combination
- Vehicle and road-type combination
- Speed multiplied by number of vehicles
- Casualties per vehicle

The saved model metadata lists the feature columns used by the prediction application.

### 4. PCA and K-Means Clustering

- **Principal Component Analysis (PCA):** used to reduce feature dimensions for exploratory analysis.
- **K-Means:** used to explore possible groups in the accident data. The notebook sets the selected cluster count to three after examining the elbow curve.

These are exploratory analyses and are not the final severity classification model.

### 5. Supervised Model Training

The notebook compares these classifiers:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Extra Trees
5. Gradient Boosting
6. Hist Gradient Boosting
7. K-Nearest Neighbours (KNN)

The models are evaluated using classification metrics and visual comparisons.

### 6. Hyperparameter Tuning

The notebook applies `GridSearchCV` with stratified 3-fold cross-validation to tune a Random Forest classifier. The scoring metric used for the search is weighted F1-score.

### 7. Model Saving

The notebook saves the selected model and supporting preprocessing artifacts in the `model/` directory using Joblib. The Streamlit application loads these saved files to make predictions.

## 📊 Visualizations

The repository includes charts generated during the analysis.

### Accident Severity Distribution

![Accident severity distribution](chart_01_severity_distribution.png)

### Accident Severity by District

![Severity by district](chart_05_severity_by_district.png)

### Accident Severity by Time

![Severity by time](chart_06_severity_by_time.png)

### Severity by Vehicle Type

![Severity by vehicle type](chart_07_severity_by_vehicle_type.png)

### Severity by Road Surface

![Severity by road surface](chart_08_severity_by_road_surface.png)

### Severity by Weather

![Severity by weather](chart_09_severity_by_weather.png)

### Feature Importance

![Feature importance](chart_12_feature_importance.png)

### PCA Analysis

![PCA analysis](chart_13_pca.png)

### K-Means Clustering

![K-Means clustering](chart_14_kmeans.png)

### Model Comparison

![Model comparison](chart_15_model_comparison.png)

### Confusion Matrices

![Confusion matrices](chart_16_confusion_matrices.png)

### Classification Report

![Classification report](chart_17_classification_report.png)

### ROC-AUC Analysis

![ROC-AUC analysis](chart_18_roc_auc.png)

### Grid Search Results

![Grid search results](chart_19_gridsearch.png)

> The chart filenames above follow the image files included in the supplied project archive. Keep the images in the repository root for these links to work.

## 📈 Saved Model Information

The supplied `model/model_metadata.json` records the following model details:

| Metric | Saved value |
|---|---:|
| Selected model | Gradient Boosting |
| Accuracy | 0.355 (35.5%) |
| Precision | 0.3546 |
| Recall | 0.3550 |
| Weighted F1-score | 0.3544 |

These are the values stored in the supplied metadata file; they are not a guarantee of performance on new or unseen data. Review the notebook's evaluation outputs before drawing conclusions about model quality.

## ⚙️ Installation Guide

### Prerequisites

- Python 3.10 or later recommended.
- Git (optional, for cloning the repository).
- The project files, including the `model/` directory.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/road-accident-severity-prediction.git
cd road-accident-severity-prediction
```

Replace `YOUR-USERNAME` with your GitHub username. Alternatively, download the repository as a ZIP file and extract it.

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

Create a `requirements.txt` file containing:

```text
streamlit
numpy
pandas
matplotlib
scikit-learn
joblib
openpyxl
xlrd
```

Then install the packages:

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

Make sure the `model/` folder and its required `.pkl` files are present. From the project root, run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open that address in your web browser.

## 🖥️ Using the Prediction Application

1. Start the application with `streamlit run app.py`.
2. Open the local Streamlit URL in your browser.
3. Navigate to the **Predict** section.
4. Enter the requested accident details.
5. Submit the prediction form.
6. Review the predicted severity category and the confidence information displayed by the application, when available.

The application uses the saved model and preprocessing artifacts in the `model/` folder. If those files are missing or incompatible, the prediction may fail.

## 🗃️ Dataset and Large File Notes

The supplied project archive contains two particularly large files:

- `Accident_Information.csv` (approximately 672.77 MB)
- `Vehicle_Information.csv` (approximately 614.57 MB)

GitHub blocks ordinary Git files larger than 100 MB, and GitHub's browser upload has a smaller per-file limit. Do not attempt to upload these large files as ordinary repository files.

Keep them locally or host them in an appropriate dataset storage location, then document the download instructions here. The saved model metadata identifies `sl_accident_final.csv` as the dataset file associated with the saved model. Check that this file is included in the repository if you intend to reproduce the notebook workflow.

## 📸 Application Screenshots

Add screenshots of the running Streamlit application to a folder named `screenshots/`, then update the image paths below.

```markdown
![Application home screen](screenshots/home.png)
![Prediction page](screenshots/prediction.png)
![Prediction result](screenshots/result.png)
![Performance dashboard](screenshots/performance.png)
```

The current project archive contains analysis chart images, but does not include confirmed screenshots of the running application. Capture these screenshots after launching the app.

## ⚠️ Limitations

- Model predictions depend on the quality, coverage, and representativeness of the training data.
- The saved evaluation metrics indicate that the current model has room for improvement.
- The model should be validated on suitable unseen data before any real-world use.
- This project is intended for learning, experimentation, and demonstration—not as a replacement for professional emergency or road-safety decisions.

## 🚀 Future Improvements

- Improve data quality and investigate class imbalance.
- Evaluate additional algorithms and tuning strategies.
- Validate the model using suitable independent test data.
- Improve prediction performance and calibration.
- Add more informative explanations for individual predictions.
- Deploy the Streamlit application to a hosting platform.

## 👨‍💻 Author

**Ruwin Kaushalya**

Machine Learning | Python | Data Analysis | Software Engineering

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
