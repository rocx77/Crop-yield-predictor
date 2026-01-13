import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

FEATURE_COLUMNS = [
    'Area', 'Temperature', 'Precipitaion', 'Humidity', 'Soil_type:_chalky',
    'Soil_type:_clay', 'Soil_type:_loamy', 'Soil_type:_peaty',
    'Soil_type:_sandy', 'Soil_type:_silt',
    'District:_AHMEDNAGAR', 'District:_AKOLA', 'District:_AMRAVATI',
    'District:_AURANGABAD', 'District:_BEED', 'District:_BHANDARA',
    'District:_BULDHANA', 'District:_CHANDRAPUR', 'District:_DHULE',
    'District:_GADCHIROLI', 'District:_GONDIA', 'District:_HINGOLI',
    'District:_JALGAON', 'District:_JALNA', 'District:_KOLHAPUR',
    'District:_LATUR', 'District:_NAGPUR', 'District:_NANDED',
    'District:_NANDURBAR', 'District:_NASHIK', 'District:_OSMANABAD',
    'District:_PARBHANI', 'District:_PUNE', 'District:_SANGLI',
    'District:_SATARA', 'District:_SOLAPUR', 'District:_THANE',
    'District:_WARDHA', 'District:_WASHIM', 'District:_YAVATMAL',
    'Crop:_Bajra', 'Crop:_Jowar', 'Crop:_Wheat', 'Season:_Kharif',
    'Season:_Rabi', 'Season:_Rabi       ',
]

def main():
    data_path = 'Final_Data.csv'
    try:
        df = pd.read_csv(data_path, encoding='utf-8-sig')
    except FileNotFoundError:
        print(f"Error: Dataset not found at {data_path}")
        return

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    X = df[FEATURE_COLUMNS]
    y = df['Yield']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("Model Evaluation Metrics:")
    print(f"R-squared (R²): {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

if __name__ == '__main__':
    main()
