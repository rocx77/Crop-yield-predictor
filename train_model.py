import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import learning_curve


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


def plot_feature_importance(model, feature_names, top_n=20):
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]
    
    plt.figure(figsize=(12, 8))
    plt.title(f'Top {top_n} Feature Importances')
    plt.barh(range(len(indices)), importances[indices], color='b', align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("Saved feature importance plot to feature_importance.png")


def plot_learning_curve(estimator, title, X, y, ylim=None, cv=None, n_jobs=None, train_sizes=np.linspace(.1, 1.0, 5)):
    plt.figure(figsize=(10, 6))
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score (R-squared)")
    
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes, scoring='r2')
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    plt.grid()
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig('learning_curve.png')
    print("Saved learning curve plot to learning_curve.png")


def main():
	data_path = 'Final_Data.csv'
	if not os.path.exists(data_path):
		raise FileNotFoundError(f"Dataset not found: {data_path}")

	# Read with BOM handling
	df = pd.read_csv(data_path, encoding='utf-8-sig')

	# Ensure all required feature columns exist
	for col in FEATURE_COLUMNS:
		if col not in df.columns:
			# Missing columns default to zero
			df[col] = 0

	# Features and target
	X = df[FEATURE_COLUMNS].copy()
	if 'Yield' not in df.columns:
		raise ValueError("Target column 'Yield' not found in dataset")
	y = df['Yield'].astype(float)

	# Train RandomForestRegressor
	model = RandomForestRegressor(
		n_estimators=300,
		random_state=42,
		n_jobs=-1,
	)
	model.fit(X, y)

	# --- Visualizations ---
	print("\nGenerating training visualizations...")
	
	# 1. Plot Feature Importance
	plot_feature_importance(model, FEATURE_COLUMNS)
	
	# 2. Plot Learning Curve
	title = "Learning Curve (Random Forest)"
	plot_learning_curve(model, title, X, y, cv=5, n_jobs=-1)

	# Save new model compatible with current scikit-learn
	out_path = 'RF_Model_ctk.pkl'
	with open(out_path, 'wb') as f:
		pickle.dump(model, f)
	print(f"\nSaved trained model to {out_path}")


if __name__ == '__main__':
	main()


