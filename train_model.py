import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("heart.csv")

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scale data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Random Forest
rf = RandomForestClassifier(random_state=42)

rf.fit(X_train, y_train)

# Accuracy
pred = rf.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model and scaler
joblib.dump(rf, "heart_disease_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and Scaler saved successfully!")

# Get the first patient with no heart disease
healthy_patient = df[df['target'] == 0].iloc[0]

print(healthy_patient)