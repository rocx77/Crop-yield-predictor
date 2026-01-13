import os
import datetime
import pickle
import sys
import requests
import pandas as pd
from bs4 import BeautifulSoup

# UI
import customtkinter as ctk
from tkinter import messagebox


# -----------------------------
# Model and feature definitions
# -----------------------------

MODEL_PATHS = [
	"RF_Model_ctk.pkl",  # newly trained compatible model
	"RF_Model",          # original filename in repo
	"RF_model_Py3",      # python 3 variant if present
]

# Exact column order expected by the trained model (copied from RF_predict.py)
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

DISTRICTS = [
	'AHMEDNAGAR', 'AKOLA', 'AMRAVATI', 'AURANGABAD', 'BEED', 'BHANDARA',
	'BULDHANA', 'CHANDRAPUR', 'DHULE', 'GADCHIROLI', 'GONDIA', 'HINGOLI',
	'JALGAON', 'JALNA', 'KOLHAPUR', 'LATUR', 'NAGPUR', 'NANDED', 'NANDURBAR',
	'NASHIK', 'OSMANABAD', 'PARBHANI', 'PUNE', 'SANGLI', 'SATARA', 'SOLAPUR',
	'THANE', 'WARDHA', 'WASHIM', 'YAVATMAL'
]

CROPS = ['Jowar', 'Bajra', 'Wheat']

SOIL_TYPES = ['chalky', 'clay', 'loamy', 'sandy', 'silt']

# City dropdown options (defaults based on districts list)
CITY_OPTIONS = [
	"PUNE", "MUMBAI", "NASHIK", "NAGPUR", "AURANGABAD", "KOLHAPUR",
	"SATARA", "SANGLI", "THANE", "JALGAON", "AKOLA", "AMRAVATI",
	"LATUR", "SOLAPUR", "OSMANABAD", "PARBHANI", "BEED", "WARDHA",
	"WASHIM", "YAVATMAL", "GONDIA", "DHULE"
]

# District to representative weather city mapping
DISTRICT_TO_CITY = {
	"PUNE": "PUNE",
	"MUMBAI": "MUMBAI",
	"NASHIK": "NASHIK",
	"NAGPUR": "NAGPUR",
	"AURANGABAD": "AURANGABAD",
	"KOLHAPUR": "KOLHAPUR",
	"SATARA": "SATARA",
	"SANGLI": "SANGLI",
	"THANE": "THANE",
	"JALGAON": "JALGAON",
	"AKOLA": "AKOLA",
	"AMRAVATI": "AMRAVATI",
	"LATUR": "LATUR",
	"SOLAPUR": "SOLAPUR",
	"OSMANABAD": "OSMANABAD",
	"PARBHANI": "PARBHANI",
	"BEED": "BEED",
	"WARDHA": "WARDHA",
	"WASHIM": "WASHIM",
	"YAVATMAL": "YAVATMAL",
	"GONDIA": "GONDIA",
	"DHULE": "DHULE",
	"AHMEDNAGAR": "AHMEDNAGAR",
	"BHANDARA": "BHANDARA",
	"BULDHANA": "BULDHANA",
	"CHANDRAPUR": "CHANDRAPUR",
	"HINGOLI": "HINGOLI",
	"JALNA": "JALNA",
	"NANDED": "NANDED",
	"NANDURBAR": "NANDURBAR",
}

# Validation bounds for Area (hectares)
MIN_AREA = 1.0
MAX_AREA = 1000000.0


def load_model():
	last_err = None
	for path in MODEL_PATHS:
		if os.path.exists(path):
			try:
				# Compatibility shim for old scikit-learn pickles that reference
				# deprecated module path 'sklearn.ensemble.forest'. Map it to the
				# current private module so unpickling succeeds on newer versions.
				try:
					import sklearn.ensemble._forest as _sk_forest
					sys.modules['sklearn.ensemble.forest'] = _sk_forest
				except Exception:
					pass

				# Compatibility shim for old path 'sklearn.tree.tree' used by
				# DecisionTree-based estimators. Map to current private module.
				try:
					import sklearn.tree._classes as _sk_tree_classes
					sys.modules['sklearn.tree.tree'] = _sk_tree_classes
				except Exception:
					pass
				with open(path, 'rb') as f:
					return pickle.load(f)
			except Exception as e:
				last_err = e
	if last_err:
		raise RuntimeError(f"Failed to load model from {MODEL_PATHS}: {last_err}")
	else:
		raise FileNotFoundError(f"Model file not found. Tried: {MODEL_PATHS}")


def fetch_weather(openweather_api_key: str, city_name: str):
	"""Return (temperature_celsius, humidity_percent, precipitation_approx_mm) with fallbacks.

	- Temperature, humidity from OpenWeatherMap current weather.
	- Precipitation approximated via scraping WorldWeatherOnline (as in original), fallback 0 on error.
	"""
	if not city_name:
		city_name = 'PUNE'

	# Default values (fallbacks)
	temp_c = 0.0
	humidity = 0.0
	precip_mm = 0.0

	# OpenWeatherMap
	try:
		if openweather_api_key:
			base_url = "http://api.openweathermap.org/data/2.5/weather"
			resp = requests.get(base_url, params={"appid": openweather_api_key, "q": city_name}, timeout=8)
			data = resp.json()
			if isinstance(data, dict) and str(data.get("cod")) != "404":
				main = data.get("main", {})
				if "temp" in main:
					temp_c = float(main["temp"]) - 273.0
				if "humidity" in main:
					humidity = float(main["humidity"]) or 0.0
	except Exception:
		pass

	# WorldWeatherOnline (HTML scraping, same approach as legacy script)
	try:
		wwo_url = 'https://www.worldweatheronline.com/lang/en-in/pune-weather/maharashtra/in.aspx'
		p2 = requests.get(wwo_url, timeout=8)
		s2 = BeautifulSoup(p2.content, 'html.parser')
		preci_table = s2.find_all('div', attrs={'class': 'tb_cont_item', 'style': 'background-color:#ffffff;'})
		precip_mm_local = 0.0
		for ele in preci_table[21::2]:
			if ele.text == '0.00 mm':
				precip_mm_local += float(ele.text.replace("mm", "").strip())
		precip_mm_local *= 6
		precip_mm = precip_mm_local

		humi_table = s2.find_all('div', attrs={'class': 'tb_row tb_rain'})
		humi_vals = []
		for ele in humi_table:
			if len(ele.text) > 15:
				parts = ele.text.replace("Rain", "").split("%")[:-1]
				for p in parts:
					p = p.strip()
					if p:
						humi_vals.append(float(p))
		if humi_vals:
			humidity = sum(humi_vals) * 6
	except Exception:
		pass

	return temp_c, humidity, precip_mm


def build_feature_vector(district: str, crop: str, area_ha: float, soil: str, temp_c: float, precip_mm: float, humidity: float):
	index_map = {col: idx for idx, col in enumerate(FEATURE_COLUMNS)}
	vec = {col: 0 for col in FEATURE_COLUMNS}

	# One-hot fields
	d_key = f"District:_{district.upper()}"
	c_key = f"Crop:_{crop}"
	s_key = f"Soil_type:_{soil}"
	if d_key in vec:
		vec[d_key] = 1
	if c_key in vec:
		vec[c_key] = 1
	if s_key in vec:
		vec[s_key] = 1

	# Numeric
	vec['Area'] = float(area_ha)
	vec['Temperature'] = float(temp_c)
	vec['Precipitaion'] = float(precip_mm)
	vec['Humidity'] = float(humidity)

	# Season flag
	now = datetime.datetime.today()
	season_key = 'Season:_Kharif' if (now.month >= 7 and now.month <= 10) else 'Season:_Rabi'
	if season_key in vec:
		vec[season_key] = 1

	# DataFrame with a single row
	return pd.DataFrame.from_records(vec, index=[0])


class CropYieldApp(ctk.CTk):
	def __init__(self):
		super().__init__()
		self.title("Crop Yield Prediction")
		self.geometry("980x640")
		ctk.set_appearance_mode("System")
		ctk.set_default_color_theme("blue")

		# Load model
		try:
			self.model = load_model()
		except Exception as e:
			messagebox.showerror("Model Error", str(e))
			raise

		# Sidebar frame
		self.sidebar = ctk.CTkFrame(self, width=260, corner_radius=0)
		self.sidebar.pack(side="left", fill="y")

		self.content = ctk.CTkFrame(self)
		self.content.pack(side="right", fill="both", expand=True)

		# Sidebar: app settings
		ctk.CTkLabel(self.sidebar, text="Settings", font=("Segoe UI", 18, "bold")).pack(pady=(16, 8))

		# API key is hardcoded per user request; input removed from UI

		self.city_var = ctk.StringVar(value="PUNE")
		ctk.CTkLabel(self.sidebar, text="Weather City (auto)").pack(anchor="w", padx=16)
		self.city_combo = ctk.CTkComboBox(self.sidebar, values=CITY_OPTIONS, variable=self.city_var, state="disabled")
		self.city_combo.pack(fill="x", padx=16, pady=(0, 8))

		self.predict_btn = ctk.CTkButton(self.sidebar, text="Predict Yield", command=self.on_predict_clicked)
		self.predict_btn.pack(padx=16, pady=16, fill="x")

		# Content: inputs and result
		form = ctk.CTkFrame(self.content)
		form.pack(padx=24, pady=24, fill="both", expand=True)

		# Row 1: District, Crop
		row1 = ctk.CTkFrame(form)
		row1.pack(fill="x", pady=8)

		ctk.CTkLabel(row1, text="District").pack(side="left", padx=(0, 12))
		self.district_var = ctk.StringVar(value="PUNE")
		self.district_combo = ctk.CTkComboBox(row1, values=DISTRICTS, variable=self.district_var, width=220, command=self.on_district_change)
		self.district_combo.pack(side="left")

		ctk.CTkLabel(row1, text="Crop").pack(side="left", padx=(24, 12))
		self.crop_var = ctk.StringVar(value=CROPS[0])
		self.crop_combo = ctk.CTkComboBox(row1, values=CROPS, variable=self.crop_var, width=180)
		self.crop_combo.pack(side="left")

		# Row 2: Soil, Area
		row2 = ctk.CTkFrame(form)
		row2.pack(fill="x", pady=8)

		ctk.CTkLabel(row2, text="Soil Type").pack(side="left", padx=(0, 12))
		self.soil_var = ctk.StringVar(value=SOIL_TYPES[1])
		self.soil_combo = ctk.CTkComboBox(row2, values=SOIL_TYPES, variable=self.soil_var, width=180)
		self.soil_combo.pack(side="left")

		ctk.CTkLabel(row2, text="Area (hectares)").pack(side="left", padx=(24, 12))
		self.area_var = ctk.StringVar(value="100")
		self.area_entry = ctk.CTkEntry(row2, textvariable=self.area_var, width=160)
		self.area_entry.pack(side="left")

		# Inline error for area validations
		self.area_error = ctk.CTkLabel(form, text="", text_color="#b3261e", font=("Segoe UI", 11))
		self.area_error.pack(anchor="w", padx=4)

		# Row 3: Weather preview (expanded)
		row3 = ctk.CTkFrame(form)
		row3.pack(fill="x", pady=(8, 16))

		self.weather_card = ctk.CTkFrame(row3, corner_radius=12)
		self.weather_card.pack(fill="x", expand=True)
		ctk.CTkLabel(self.weather_card, text="Weather", font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=12, pady=(10, 4))
		self.weather_label = ctk.CTkLabel(self.weather_card, text="City: —\nTemp: —  |  Humidity: —  |  Precip: —", justify="left", font=("Segoe UI", 13))
		self.weather_label.pack(anchor="w", padx=12, pady=(0, 10))

		# Result panel
		self.result_card = ctk.CTkFrame(form, corner_radius=12)
		self.result_card.pack(fill="both", expand=True)

		self.result_title = ctk.CTkLabel(self.result_card, text="Prediction Result", font=("Segoe UI", 18, "bold"))
		self.result_title.pack(pady=(12, 4))

		self.result_text = ctk.CTkLabel(self.result_card, text="—", font=("Segoe UI", 24))
		self.result_text.pack(pady=(0, 16))

		self.status_text = ctk.CTkLabel(self.result_card, text="Ready", font=("Segoe UI", 12))
		self.status_text.pack(pady=(0, 6))

		# Progress bar
		self.progress = ctk.CTkProgressBar(self.result_card)
		self.progress.set(0)
		self.progress.pack(fill="x", padx=18, pady=(0, 12))

		# Yield thresholds (kept for potential future use)
		self.low_thr, self.high_thr = self._load_yield_thresholds()

		# Initialize auto city based on default district
		try:
			self.on_district_change(self.district_var.get())
		except Exception:
			pass

	def on_district_change(self, value: str):
		city = DISTRICT_TO_CITY.get(value.strip().upper(), "PUNE")
		self.city_var.set(city)

	def on_predict_clicked(self):
		try:
			# Start loading UI
			self.status_text.configure(text="Fetching weather and predicting…")
			self.progress.configure(mode="indeterminate")
			self.progress.start()

			# Read inputs
			district = self.district_var.get().strip().upper()
			crop = self.crop_var.get().strip()
			soil = self.soil_var.get().strip()
			area_str = self.area_var.get().strip()
			# Auto map city by district
			city = DISTRICT_TO_CITY.get(district, "PUNE")
			self.city_var.set(city)
			api_key = "1ac6cb0dab2132de3f4923f46c72f4d0"

			# Validate Area: numeric-only and within bounds
			self.area_error.configure(text="")
			try:
				float(area_str)
			except Exception:
				self.area_error.configure(text="Area must be a number (hectares)")
				raise ValueError("Area must be a number (hectares).")
			area = float(area_str)
			if area < MIN_AREA or area > MAX_AREA:
				self.area_error.configure(text=f"Area must be between {MIN_AREA:g} and {MAX_AREA:g} ha")
				raise ValueError("Area out of acceptable bounds.")

			# Fetch weather
			temp_c, humi, preci = fetch_weather(api_key, city)
			self.weather_label.configure(text=f"City: {city}\nTemp: {temp_c:.1f}°C  |  Humidity: {humi:.1f}%  |  Precip: {preci:.2f} mm")

			# Build vector and enforce exact training column order
			df = build_feature_vector(district, crop, area, soil, temp_c, preci, humi)
			df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
			pred = float(self.model.predict(df)[0])

			self.result_text.configure(text=f"Estimated yield: {pred:.3f} tons")
			# Reset any prior color-coding to theme defaults
			try:
				self.result_card.configure(fg_color=None)
				self.result_title.configure(text_color=None)
				self.result_text.configure(text_color=None)
			except Exception:
				pass
			self.status_text.configure(text="Prediction successful")

		except Exception as e:
			self.status_text.configure(text=f"Error: {e}")
			messagebox.showerror("Prediction Error", str(e))
		finally:
			# Stop loading UI
			try:
				self.progress.stop()
				self.progress.configure(mode="determinate")
				self.progress.set(1)
			except Exception:
				pass

	def _apply_yield_style(self, predicted_yield: float):
		"""Color the result card based on yield thresholds."""
		low, high = self.low_thr, self.high_thr
		if predicted_yield >= high:
			# Green
			self.result_card.configure(fg_color=("#e8f7ee", "#143d26"))
			self.result_title.configure(text_color=("#0b6b3a", "#b7f7d0"))
			self.result_text.configure(text_color=("#0b6b3a", "#b7f7d0"))
		elif predicted_yield <= low:
			# Red
			self.result_card.configure(fg_color=("#fdeaea", "#4a1212"))
			self.result_title.configure(text_color=("#8a1f1f", "#ffb3b3"))
			self.result_text.configure(text_color=("#8a1f1f", "#ffb3b3"))
		else:
			# Yellow
			self.result_card.configure(fg_color=("#fff8e6", "#4a3b14"))
			self.result_title.configure(text_color=("#8a6d1f", "#ffe6a3"))
			self.result_text.configure(text_color=("#8a6d1f", "#ffe6a3"))

	def _load_yield_thresholds(self):
		"""Compute yield low/high thresholds from dataset quartiles, fallback to defaults."""
		try:
			import pandas as _pd
			df = _pd.read_csv('Final_Data.csv', encoding='utf-8-sig')
			if 'Yield' in df.columns:
				q25 = float(df['Yield'].quantile(0.25))
				q75 = float(df['Yield'].quantile(0.75))
				return q25, q75
		except Exception:
			pass
		# Defaults if dataset not available: choose broad ranges
		return 100000.0, 250000.0


def main():
	app = CropYieldApp()
	app.mainloop()


if __name__ == "__main__":
	main()


