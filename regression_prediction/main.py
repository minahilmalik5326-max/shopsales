import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("students (1).csv")

# Display first 5 rows
print(df.head())

# Dataset shape
print("Shape:", df.shape)

# Column information
print(df.info())

# Statistical summary
print(df.describe())

# Missing values
print(df.isnull().sum())

# Check duplicate rows
print("Duplicates:", df.duplicated().sum())
# Separate numerical and categorical columns

numerical_cols = ['hours', 'attendance']

categorical_cols = [
    'city',
    'shift',
    'certificate'
]

# Fill missing numerical values
for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Check missing values again
print(df.isnull().sum())

print("Cleaned dataset:")
print(df.head())
# Independent variables
X = df[
    ['hours', 'attendance', 'city',
     'shift', 'certificate']
]

# Dependent variable
y = df['result']

print(X.head())
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)

# Create model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)

print("Model trained successfully!")
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification report
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.title("Student Result Prediction")
plt.show()
new_student = pd.DataFrame({
    'hours': [8],
    'attendance': [90],
    'city': ['Lahore'],
    'shift': ['Morning'],
    'certificate': ['Yes']
})

prediction = model.predict(new_student)

print("Predicted Student Result:", prediction[0])

# Prediction probabilities
probability = model.predict_proba(new_student)

print("Probabilities:", probability)