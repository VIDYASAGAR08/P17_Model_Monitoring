import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

print("="*60)
print("CUSTOMER PURCHASE PREDICTION MONITORING SYSTEM")
print("="*60)

print("\nLoading Marketing Dataset...")

df = pd.read_csv("marketing.csv")

print("Dataset Loaded Successfully")

df = df.select_dtypes(include=["int64","float64"]).dropna()

print("Numeric Features Selected")

reference_data, current_data = train_test_split(
    df,
    test_size=0.5,
    random_state=42
)

print("Reference Dataset Created")
print("Current Dataset Created")

X_train = reference_data.iloc[:, :-1]
y_train = reference_data.iloc[:, -1]

X_test = current_data.iloc[:, :-1]
y_test = current_data.iloc[:, -1]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)

print("\nModel Trained Successfully")
print("Mean Squared Error:", round(mse,4))

print("\nGenerating Drift Report...")

report = Report(
    metrics=[
        DataDriftPreset()
    ]
)

report.run(
    reference_data=reference_data,
    current_data=current_data
)

report.save_html("drift_analysis_report.html")

print("Drift Report Generated Successfully")

print("HTML Report Saved As drift_analysis_report.html")

print("\nExperiment Completed Successfully!")

print("="*60)