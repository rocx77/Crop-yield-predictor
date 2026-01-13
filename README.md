# 🌾 Crop Yield Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![CustomTkinter](https://img.shields.io/badge/CustomTkinter-UI-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Maintained-brightgreen?style=for-the-badge)

A powerful, user-friendly desktop application that empowers farmers and agricultural planners to predict crop yields with high accuracy. Built with **Python** and **Machine Learning**, this tool analyzes historical data, soil conditions, and live weather metrics to provide actionable insights.

---

## 📖 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Model Performance & Insights](#-model-performance--insights)
- [Tech Stack](#-tech-stack)
- [Installation & Usage](#-installation--usage)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)

---

## 🚀 Overview

Agricultural yield is often unpredictable due to varying weather patterns and soil conditions. This project solves that problem by using a **Random Forest Regressor** model trained on **20 years of historical data** from 30 districts in Maharashtra, India.

The application allows users to input specific farming parameters and fetches real-time weather data to estimate crop production (in tons), helping in better resource planning and economic forecasting.

---

## ✨ Key Features

*   **🌱 Accurate Predictions:** Uses a robust Random Forest model (approx. 86% accuracy).
*   **💻 Modern UI:** Clean, dark-mode friendly interface built with `CustomTkinter`.
*   **🌦️ Live Weather Integration:** Automatically fetches temperature, humidity, and precipitation data (via OpenWeatherMap or web scraping).
*   **🌍 Comprehensive Data:** supports multiple crops (Jowar, Bajra, Wheat, etc.) and soil types across various districts.
*   **📊 Insightful Visualization:** Understands which factors impact yield the most.

---

## 📈 Model Performance & Insights

We believe in transparency. Here is how our model performs and what it prioritizes:

### 1. Learning Curve
The model demonstrates steady learning, effectively reducing error as more training examples are provided. This indicates a well-fitted model that generalizes well to new data without significant overfitting.

![Learning Curve](learning_curve.png)
*Figure 1: Learning Curve showing the model's performance improvement over training size.*

### 2. Feature Importance
What matters most for a good harvest? Our analysis reveals that **Area**, **Temperature**, and **Precipitation** are the dominant factors driving crop yield.

![Feature Importance](feature_importance.png)
*Figure 2: Feature Importance chart highlighting the most critical variables.*

---

## 🛠 Tech Stack

*   **Language:** Python 3.x
*   **Machine Learning:** Scikit-learn (Random Forest Regressor)
*   **Data Processing:** Pandas, NumPy
*   **GUI:** CustomTkinter
*   **Web Scraping/API:** Requests, BeautifulSoup, OpenWeatherMap API

---

## 📥 Installation & Usage

Follow these steps to get the app running on your local machine.

### Prerequisites
Ensure you have Python installed.

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/crop-yield-prediction.git
cd crop-yield-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements_ctk.txt
```

### 3. Run the Application
```bash
python app_ctk.py
```

### (Optional) Configure Weather API
To use the OpenWeatherMap API for live weather data instead of the default scraper:
*   **Windows (PowerShell):** `setx OWM_API_KEY "YOUR_API_KEY"`
*   **Linux/Mac:** `export OWM_API_KEY="YOUR_API_KEY"`

---

## 🧠 How It Works

Think of this project as a **"Magic Calculator"** for farming:

1.  **Input:** You provide the **District**, **Crop**, **Soil Type**, and **Land Area**.
2.  **Context:** The app automatically grabs the current **Weather Conditions** (Temperature, Humidity, Rain).
3.  **Process:** The "Brain" (our trained Random Forest model) compares this information against 20 years of patterns it has learned.
4.  **Output:** It calculates and predicts the expected **Yield in Tons**.

---

## 📂 Project Structure

*   `app_ctk.py`: Main desktop application (GUI).
*   `train_model.py`: Script used to train the machine learning model.
*   `evaluate_model.py`: Script to generate performance metrics and graphs.
*   `RF_Model_ctk.pkl`: The saved, pre-trained model file.
*   `Final_Data.csv`: Historical dataset used for training.
*   `CASE_STUDY.md`: Detailed documentation and case study of the project.

---

## 📜 License

This project is open-source and available for educational and non-commercial use.

---

*Created with ❤️ by [Your Name]*