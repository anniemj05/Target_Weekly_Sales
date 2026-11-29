import joblib

# Load the regression model
reg_model = joblib.load(
    "Model/linear_regression_model.joblib"
)

# Load the regression scaler
reg_scaler = joblib.load(
    "Model/reg_scaler.joblib"
)

# Load the classification model
clf_model = joblib.load(
    "Model/logistic_regression_model.joblib"
)

# Load the classification scaler
clf_scaler = joblib.load(
    "Model/clf_scaler.joblib"
)

# Load the training median
train_median = joblib.load(
    "Model/train_median.joblib"
)

print("All models loaded successfully!")
print("Training median:", train_median)
# Check the number of input features
print("Regression features:",
      reg_model.n_features_in_)

print("Classification features:",
      clf_model.n_features_in_)

# Check scaler input features
print("Regression scaler:",
      reg_scaler.feature_names_in_)

print("Classification scaler:",
      clf_scaler.feature_names_in_)

import pandas as pd

# Create sample input
sample_data = pd.DataFrame([{
    "Holiday_Flag": 0,
    "Temperature": 65,
    "Fuel_Price": 2.80,
    "CPI": 211.5,
    "Unemployment": 7.5,
    "Month": 11,
    "sales_lag_1": 1600000
}])

# Scale the input
reg_scaled = reg_scaler.transform(sample_data)
clf_scaled = clf_scaler.transform(sample_data)

# Make predictions
sales_prediction = reg_model.predict(reg_scaled)

demand_prediction = clf_model.predict(clf_scaled)

# Display results
print("Predicted weekly sales:", sales_prediction[0])

if demand_prediction[0] == 1:
    print("High demand predicted")
else:
    print("Low demand predicted")