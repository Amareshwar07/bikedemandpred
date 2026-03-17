# Bike Demand Prediction 🚲

This project predicts the number of bikes that will be rented based on weather and time conditions using Machine Learning.

---

## 📌 Project Overview

Bike sharing companies need to know how many bikes will be required at different times.
This project uses historical bike rental data to train a Machine Learning model that predicts bike demand.

---

## 🧠 Machine Learning Model

Model used:

* Random Forest Regressor

Model performance:

* **R² Score: 0.94**

This means the model explains about **94% of the variance in bike demand**.

---

## 📊 Features Used

The model uses the following features to predict bike demand:

* Season
* Year
* Month
* Hour
* Holiday
* Weekday
* Working Day
* Weather Situation
* Temperature
* Feeling Temperature
* Humidity
* Wind Speed

Target variable:

* **cnt → Number of bikes rented**

---

## 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Matplotlib
* Seaborn

---

## 📂 Project Structure

bike-demand-prediction
│
├── data
│   └── hour.csv
│
├── models
│   └── bike_model.pkl
│
├── train_model.py
├── eda.py
├── app.py
├── requirements.txt
└── README.md

---

## ▶️ How to Run the Project

1. Clone the repository

```
git clone <repo-link>
```

2. Install required libraries

```
pip install -r requirements.txt
```

3. Train the model

```
python train_model.py
```

4. Run the dashboard

```
streamlit run app.py
```

---

## 🎯 Project Pipeline

Dataset
↓
EDA (Exploratory Data Analysis)
↓
Feature Engineering
↓
Model Training
↓
Model Evaluation
↓
Streamlit Dashboard

---

## 📈 Future Improvements

* Add better UI controls (sliders, dropdowns)
* Deploy the dashboard online
* Compare more ML models
* Add more feature engineering

