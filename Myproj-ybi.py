import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import pandas as pd
import numpy as np

admission = pd.read_csv('https://github.com/ybifoundation/Dataset/raw/main/Admission%20Chance.csv')

y = admission['Chance of Admit ']
X = admission.drop(['Serial No','Chance of Admit '],axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=2529)

model = LinearRegression()

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"Mean Absolute Error: {mae}")
print(f"Mean Absolute Percentage Error: {mape}")
print(f"Mean Squared Error: {mse}")

MODEL_INTERCEPT = -1.2831244932033998
MODEL_COEFFICIENTS = np.array([0.00204057, 0.00287273, 0.00566887, -0.00380559, 0.01973175, 0.11314449, 0.02061553])
FEATURE_NAMES = ['GRE Score', 'TOEFL Score', 'University Rating', ' SOP', 'LOR ', 'CGPA', 'Research']
new_student_profile = {
    'GRE Score': [320],
    'TOEFL Score': [115],
    'University Rating': [4],
    ' SOP': [4.5],      # Note: Spaces in column names must match the training data
    'LOR ': [4.0],
    'CGPA': [9.0],
    'Research': [1]     # 1 for Yes, 0 for No
}
new_student_df = pd.DataFrame(new_student_profile, columns=FEATURE_NAMES)

prediction_value = (
    MODEL_INTERCEPT + 
    np.dot(new_student_df.iloc[0].values, MODEL_COEFFICIENTS)
)

# --- 4. Print the Results ---
print("--- Trained Model Coefficients ---")
for name, coef in zip(FEATURE_NAMES, MODEL_COEFFICIENTS):
    print(f"{name.strip():<20}: {coef:+.4f}")

print("\n--- New Student Profile ---")
print(new_student_df)

print("\n--- Predicted Chance of Admit ---")
print(f"Prediction: {prediction_value:.4f}")

