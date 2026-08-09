# ============================================================
# CUSTOMER CHURN PREDICTION USING LOGISTIC REGRESSION
# ============================================================

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# Step 2: Load Dataset
# ============================================================

df = pd.read_csv("customer_churn.csv")

print("=" * 60)
print("CUSTOMER CHURN PREDICTION")
print("=" * 60)

print("\nFirst 5 Records:")
print(df.head())


# ============================================================
# Step 3: Dataset Information
# ============================================================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# Step 4: Remove CustomerID
# ============================================================

if "CustomerID" in df.columns:
    df = df.drop("CustomerID", axis=1)

print("\nColumns After Removing CustomerID:")
print(df.columns.tolist())


# ============================================================
# Step 5: Remove Missing Values
# ============================================================

df = df.dropna()

print("\nDataset Shape After Cleaning:")
print(df.shape)


# ============================================================
# Step 6: Separate Features and Target
# ============================================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print("Churn")


# ============================================================
# Step 7: Identify Categorical and Numerical Columns
# ============================================================

categorical_features = [
    "Gender",
    "Contract"
]

numerical_features = [
    "Age",
    "Tenure",
    "MonthlyCharges"
]

print("\nCategorical Features:")
print(categorical_features)

print("\nNumerical Features:")
print(numerical_features)


# ============================================================
# Step 8: Create Preprocessing Pipeline
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# ============================================================
# Step 9: Create Machine Learning Pipeline
# ============================================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ]
)


# ============================================================
# Step 10: Split Dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:")
print(len(X_train))

print("\nTesting Records:")
print(len(X_test))


# ============================================================
# Step 11: Train Model
# ============================================================

model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")


# ============================================================
# Step 12: Make Predictions
# ============================================================

y_pred = model.predict(X_test)

print("\nPredicted Values:")
print(y_pred)

print("\nActual Values:")
print(y_test.values)


# ============================================================
# Step 13: Calculate Accuracy
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print("\nAccuracy:")
print(f"{accuracy * 100:.2f}%")


# ============================================================
# Step 14: Classification Report
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Stayed",
            "Churned"
        ]
    )
)


# ============================================================
# Step 15: Confusion Matrix
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# Step 16: Display Confusion Matrix
# ============================================================

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Stayed",
        "Churned"
    ],
    yticklabels=[
        "Stayed",
        "Churned"
    ]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Customer Churn Prediction - Confusion Matrix")

plt.tight_layout()

plt.show()


# ============================================================
# Step 17: Display Churn Distribution
# ============================================================

plt.figure(figsize=(7, 5))

sns.countplot(
    x=df["Churn"]
)

plt.title("Customer Churn Distribution")

plt.xlabel(
    "Churn (0 = Stay, 1 = Churn)"
)

plt.ylabel(
    "Number of Customers"
)

plt.tight_layout()

plt.show()


# ============================================================
# Step 18: Create New Customer
# ============================================================

new_customer = pd.DataFrame({
    "Gender": ["Male"],
    "Age": [30],
    "Tenure": [2],
    "MonthlyCharges": [80.0],
    "Contract": ["Month-to-month"]
})


# ============================================================
# Step 19: Predict New Customer
# ============================================================

new_prediction = model.predict(
    new_customer
)

new_probability = model.predict_proba(
    new_customer
)


# ============================================================
# Step 20: Display New Customer Details
# ============================================================

print("\n" + "=" * 60)
print("NEW CUSTOMER DETAILS")
print("=" * 60)

print("\nCustomer Information:")
print(new_customer)


# ============================================================
# Step 21: Display Prediction
# ============================================================

print("\n" + "=" * 60)
print("NEW CUSTOMER PREDICTION")
print("=" * 60)

if new_prediction[0] == 1:

    print("\nPrediction: CUSTOMER IS LIKELY TO CHURN")

else:

    print("\nPrediction: CUSTOMER IS LIKELY TO STAY")


# ============================================================
# Step 22: Display Probabilities
# ============================================================

stay_probability = new_probability[0][0] * 100
churn_probability = new_probability[0][1] * 100

print(
    f"\nStay Probability: "
    f"{stay_probability:.2f}%"
)

print(
    f"Churn Probability: "
    f"{churn_probability:.2f}%"
)


# ============================================================
# Step 23: Final Message
# ============================================================

print("\n" + "=" * 60)
print("CUSTOMER CHURN PREDICTION COMPLETED")
print("=" * 60)