# 🌍 AI powered Air Quality Forecasting and Monitoring System
### An End-to-End Air Quality Analysis, Machine Learning & Deep Learning Forecasting Project

## 📌 About the Project

Air Quality Forecast Monitoring system  is an interactive data science and machine learning project designed to understand air pollution patterns and predict future Air Quality Index (AQI) values.

Air pollution is one of the major environmental challenges affecting people's daily lives. Changes in traffic, weather conditions, industrial activities, and seasonal patterns can influence air quality. However, raw air-quality readings are not always easy to understand.

I developed this project to turn hourly air-quality data into meaningful insights using Data Science, Machine Learning, Deep Learning, and AI-based decision support.

The application allows users to upload their own air-quality dataset, explore pollution trends, compare different forecasting models, and view predictions for the next 6 to 72 hours through an interactive Streamlit dashboard.

The project also includes a synthetic sample dataset, allowing anyone to explore the application without needing external data.

---

## 🎯 Problem Statement

Air-quality monitoring systems generate large amounts of timestamped data. Although this information is useful, understanding historical patterns and predicting future pollution levels can be challenging.

Some common problems include:

- Raw sensor readings are difficult to interpret.
- Missing or inconsistent timestamps can affect analysis.
- Pollution levels change over time.
- Choosing a suitable forecasting model requires performance comparison.
- Predictions need to be presented in a way that users can understand.

This project addresses these challenges by combining data preprocessing, exploratory data analysis, predictive modelling, and an easy-to-use dashboard.

## 💡 Project Solution

I built an end-to-end forecasting application that takes hourly air-quality observations and converts them into useful information.

The application follows a complete data science workflow:

1. Upload or load air-quality data.
2. Validate and clean the dataset.
3. Convert observations into an hourly time series.
4. Explore historical pollution patterns.
5. Analyse relationships between pollutants and weather variables.
6. Train multiple forecasting models.
7. Compare model performance using evaluation metrics.
8. Generate future AQI predictions.
9. Display an AI-assisted monitoring summary.
10. Allow users to download forecast results.

---

## 🚀 Main Objectives

- Understand historical air-quality patterns.
- Perform data cleaning and preprocessing.
- Explore relationships between pollutants and weather conditions.
- Apply Machine Learning to time-series forecasting.
- Implement a Deep Learning model for prediction.
- Compare models using MAE and RMSE.
- Forecast AQI values for the next 6–72 hours.
- Build an interactive dashboard using Streamlit.
- Generate understandable monitoring insights.
- Make forecast results downloadable.

---

## ✨ Key Features

### 1. 📂 Dataset Upload
Users can upload their own CSV files containing hourly air-quality observations.

The application supports:
- Timestamp-based readings.
- AQI and AQI proxy values.
- Optional pollutant measurements.
- Optional weather-related measurements.

A sample dataset is also included for demonstration.

### 2. 🧹 Data Cleaning and Preprocessing
Before training the models, the application prepares the dataset.

The preprocessing stage includes:
- Checking missing values.
- Handling duplicate or inconsistent timestamps.
- Converting timestamps into a standard format.
- Aggregating readings into hourly intervals.
- Interpolating short gaps of up to six consecutive hours.
- Rejecting longer gaps that could affect forecasting reliability.

This step helps maintain consistency in the time-series data.

### 3. 📊 Exploratory Data Analysis (EDA)
The dashboard helps users understand the dataset through visual analysis.

EDA includes:
- Historical AQI trends.
- Hourly pollution patterns.
- Pollutant comparisons.
- Weather and pollution relationships.
- Correlation analysis.
- Recent air-quality measurements.

This makes it easier to identify patterns and understand how air quality changes over time.

### 4. 🤖 Machine Learning – Random Forest

I implemented a Random Forest Regressor to predict future AQI values.

The model uses historical AQI readings and time-based features to identify patterns and generate predictions.

Features include:
- Previous AQI values.
- Lag-based features.
- Hour of the day.
- Day and calendar cycles.

Random Forest is useful for learning nonlinear relationships within the historical data.

### 5. 🧠 Deep Learning – Neural Network

The project also includes a Multilayer Perceptron (MLP) neural network.

The network contains three hidden layers and is trained to learn patterns from historical AQI and calendar features.

This provides an opportunity to compare a neural-network approach with a traditional machine-learning model.

### 6. 📈 Model Performance Comparison

Instead of assuming that one model is always better, the project evaluates multiple approaches.

The following models are compared:

| Model | Purpose |
|---|---|
| Persistence Baseline | Uses the latest known AQI as the prediction |
| Random Forest | Machine Learning-based forecasting |
| Neural Network (MLP) | Deep Learning-based forecasting |

Evaluation metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **RMSE (Root Mean Squared Error):** Gives greater importance to larger prediction errors.

The evaluation uses a chronological holdout split, with earlier observations used for training and the latest 20% used for testing.

### 7. 🔮 Future AQI Forecasting

Users can select a forecasting horizon between 6 and 72 hours.

The application generates future AQI predictions using the selected model.

Forecasting features include:
- Short-term AQI prediction.
- Future trend visualization.
- Model selection.
- Downloadable prediction results.

The multi-hour forecast is recursive, so prediction errors may accumulate over longer horizons.

### 8. 🧠 AI-Based Monitoring Summary

The project includes an explainable, rule-based AI decision-support layer.

It combines recent readings and the selected forecast to generate a monitoring summary.

It helps communicate:
- Whether the predicted trend is increasing or decreasing.
- Whether readings are relatively stable.
- What changes may deserve further monitoring.
- A simple monitoring prompt based on the forecast.

This feature uses transparent rules rather than a paid AI API or an external language model.

### 9. 📥 Download Forecast Results

Users can download the generated forecast in CSV format.

This makes it easier to:
- Save prediction results.
- Perform additional analysis.
- Share forecasting outputs.
- Use the results in other data analysis tools.

---

## 🛠️ Technologies and Tools Used

### Programming Language
- Python

### Frontend and Dashboard
- Streamlit

### Data Science and Data Processing
- Pandas
- NumPy

### Data Visualization
- Matplotlib
- Seaborn
- Streamlit charts

### Machine Learning
- Scikit-learn
- Random Forest Regressor
- Persistence Baseline

### Deep Learning
- Multilayer Perceptron (MLP)
- Scikit-learn Neural Network implementation

### Development Tools
- VS Code
- Git
- GitHub
- Python Virtual Environment

---

## 🏗️ Project Architecture

The application follows a simple end-to-end architecture.

```text
        CSV Dataset / Sample Data
                  |
                  ▼
          Data Loading
                  |
                  ▼
       Data Cleaning & Validation
                  |
                  ▼
       Hourly Time-Series Creation
                  |
                  ▼
       Exploratory Data Analysis
                  |
                  ▼
          Feature Engineering
                  |
          ┌───────┴────────┐
          ▼                ▼
     Random Forest     Neural Network
          |                |
          └───────┬────────┘
                  ▼
          Model Evaluation
                  |
                  ▼
          Future AQI Forecast
                  |
                  ▼
        AI Monitoring Summary
                  |
                  ▼
        Interactive Dashboard
                  |
                  ▼
          CSV Download
```

---

## 📁 Project Structure

```text
air_quality_forecasting/
│
├── air_quality.py
│   └── Data cleaning, feature engineering,
│       model training, forecasting and AI summary
│
├── streamlit_app.py
│   └── Interactive Streamlit dashboard
│
├── generate_sample_data.py
│   └── Generates synthetic demonstration data
│
├── requirements.txt
│   └── Required Python libraries
│
└── data/
    └── sample_air_quality.csv
        └── Sample hourly air-quality dataset
```

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd air_quality_forecasting
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

For Windows:

```bash
.venv\Scripts\activate
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run streamlit_app.py
```

The dashboard will open in your browser.

---

## 📄 Dataset Information

The application accepts CSV files containing timestamped AQI observations.

### Required Columns

| Column | Description |
|---|---|
| timestamp | Date and time of observation |
| aqi | Air Quality Index target value |

Alternatively, users can provide `date` or `datetime` instead of `timestamp`, and `aqi_proxy` instead of `aqi`.

### Optional Columns

- pm25
- pm10
- no2
- o3
- co
- temperature_c
- humidity_pct
- wind_speed_kmh

At least 400 hourly readings are required.

Example:

```csv
timestamp,aqi
2026-01-01 00:00:00,42.1
2026-01-01 01:00:00,40.8
2026-01-01 02:00:00,43.5
2026-01-01 03:00:00,45.2
```

---

## ⚠️ Challenges Faced During Development

Building this project involved several practical challenges.

**1. Handling Missing Data**

Time-series datasets may contain missing timestamps and incomplete readings. I addressed this by implementing validation and short-gap interpolation.

**2. Maintaining Time-Series Order**

Random train-test splitting can cause future information to leak into training. I used chronological evaluation to preserve the correct time order.

**3. Feature Engineering**

The models needed useful historical information to understand AQI patterns. I created lag-based and calendar features.

**4. Comparing Different Models**

Random Forest and Neural Networks learn patterns differently. I introduced a persistence baseline and evaluation metrics to make the comparison more meaningful.

**5. Multi-Hour Forecasting**

Predicting several hours into the future is more challenging than predicting the next hour. Recursive forecasting can accumulate errors over time.

**6. Making Predictions Understandable**

Model predictions alone are not always easy for users to interpret. I added a rule-based monitoring summary to communicate the predicted direction in simpler language.

---

## 🌟 Advantages of This Project

- Combines Data Science, Machine Learning, Deep Learning, and AI concepts.
- Provides an interactive and user-friendly dashboard.
- Accepts user-uploaded datasets.
- Compares multiple forecasting approaches.
- Helps identify historical air-quality patterns.
- Generates future AQI predictions.
- Provides explainable monitoring summaries.
- Supports downloadable CSV results.
- Runs locally without paid API keys.
- Can be extended with real-world air-quality datasets.

---

## 🔮 Future Enhancements

There are several ways this project can be improved in the future:

1. Integrate real-time air-quality APIs.
2. Add LSTM and GRU models for advanced time-series forecasting.
3. Include weather forecasts as additional model inputs.
4. Add confidence intervals to communicate prediction uncertainty.
5. Support multiple cities and locations.
6. Build interactive AQI comparison maps.
7. Add historical versus predicted AQI comparisons.
8. Introduce automated model selection.
9. Deploy the application to a cloud platform.
10. Add notification features for significant predicted changes.

---

## 📊 Learning Outcomes

Through this project, I gained practical experience in:

- Working with time-series datasets.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Feature engineering.
- Machine Learning model development.
- Deep Learning fundamentals.
- Model evaluation and comparison.
- Forecasting techniques.
- Building interactive applications with Streamlit.
- Organizing and documenting an end-to-end Python project.

---

## 🔬 Important Note and Limitations

This project is developed for educational and experimental purposes.

The bundled dataset is synthetic, and its `aqi_proxy` values are not official AQI measurements. The forecasting models use historical AQI and calendar features rather than future weather forecasts.

Predictions are estimates, not guaranteed future measurements. Longer forecast horizons may have greater errors.

For real-world use, the project would require validated local sensor data, official AQI calculation standards, appropriate local thresholds, uncertainty estimates, and expert review.

**This dashboard should not be used as a public-health alert system.**

---

## 👨‍💻 Author

**Tirunam Karthik**

Aspiring AI/ML Engineer | Data Science Enthusiast

I enjoy building practical projects that combine Python, Data Science, Machine Learning, Deep Learning, and AI to solve real-world problems.

### ⭐ If you find this project useful, consider giving the repository a star!

**Learn. Build. Innovate.** 🚀
