import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier



data = pd.read_csv(r"C:\Users\91771\Desktop\studentcampusplacement2026\placement.csv")

print("Dataset Loaded Successfully")
print(data.head())

print("Shape:", data.shape)
print("\nColumns:\n", data.columns)
print("\nData Types:\n", data.dtypes)

print(" Missing Values (Before Handling):")
print(data.isnull().sum())



for col in data.columns:
    if data[col].dtype == 'object':
        # Fill categorical with mode
        data[col].fillna(data[col].mode()[0], inplace=True)
    else:
        # Fill numeric with mean
        data[col].fillna(data[col].mean(), inplace=True)

print(" Missing Values (After Handling):")
print(data.isnull().sum())

print(" Duplicate Rows (Before Removal):", data.duplicated().sum())


data.drop_duplicates(inplace=True)

print(" Duplicate Rows (After Removal):", data.duplicated().sum())

print("Final Dataset Shape:", data.shape)
print(" Sample Data:")
print(data.head())


le = LabelEncoder()

for col in data.columns:
    if data[col].dtype == 'object':
        
        # if column has only 2 unique values → Label Encoding
        

  # Binary column → Label Encoding
        if data[col].nunique() == 2:
            data[col] = le.fit_transform(data[col])
        
        # Multi-category → One-Hot Encoding
        else:
            data = pd.get_dummies(data, columns=[col], drop_first=True)

#  4. Convert Boolean to Numeric 
bool_cols = data.select_dtypes(include='bool').columns
data[bool_cols] = data[bool_cols].astype(int)


print("Encoding Completed ✅")
print("Final Shape:", data.shape)
print("\nColumns:\n", data.columns)
print("\nSample Data:\n", data.head())


num_cols = data.select_dtypes(include=['int64', 'float64']).columns


# for col in num_cols:
#     Q1 = data[col].quantile(0.25)
#     Q3 = data[col].quantile(0.75)
#     IQR = Q3 - Q1

#     lower_bound = Q1 - 1.5 * IQR
#     upper_bound = Q3 + 1.5 * IQR

#     data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]

# print("Outliers Removed Successfully ")
# print("Final Shape:", data.shape)


from sklearn.preprocessing import StandardScaler

#  Select Numeric Column
num_cols = data.select_dtypes(include=['int64', 'float64']).columns

#  Apply Stand
scaler = StandardScaler()

data[num_cols] = scaler.fit_transform(data[num_cols])

print("Standardization Applied Successfully ")
print(data.head())






target_column = 'placement_status'
data[target_column] = pd.to_numeric(data[target_column], errors='coerce')
data[target_column] = (data[target_column] > 0).astype(int)


#useless column remove
cols_to_remove = ['student_id']
for col in cols_to_remove:
    if col in data.columns:
        data.drop(columns=[col], inplace=True)

# Remove leakage columns
for col in data.columns:
    if 'salary' in col.lower():
        data.drop(columns=[col], inplace=True)


#  FEATURE IMPORTANCe
X = data.drop(columns=[target_column])
y = data[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf_temp = RandomForestClassifier(n_estimators=300, random_state=42)
rf_temp.fit(X_train, y_train)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_temp.feature_importances_
}).sort_values(by='importance', ascending=False)

print("\nFeature Importance:\n", feature_importance)

#  SELECT TOP FEATURES
top_features = feature_importance['feature'].head(20).values  # Increased features

print("\nTop Features:", top_features)


X = data[top_features]
y = data[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


#  SCALING ONLY FOR LOGISTIC 
scaler = StandardScaler()

X_train_lr = scaler.fit_transform(X_train)
X_test_lr = scaler.transform(X_test)


# MODELS 
lr = LogisticRegression(max_iter=1000)

dt = DecisionTreeClassifier(
    max_depth=6,
    class_weight='balanced',
    random_state=42
)

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    class_weight='balanced',
    random_state=42
)


# TRAINING 
lr.fit(X_train_lr, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)


#  PREDICTIONS 
y_pred_lr = lr.predict(X_test_lr)
y_pred_dt = dt.predict(X_test)
y_pred_rf = rf.predict(X_test)


#  ACCURACY 
acc_lr = accuracy_score(y_test, y_pred_lr)
acc_dt = accuracy_score(y_test, y_pred_dt)
acc_rf = accuracy_score(y_test, y_pred_rf)

print("\nLogistic Regression Accuracy:", acc_lr)
print("Decision Tree Accuracy:", acc_dt)
print("Random Forest Accuracy:", acc_rf)


#  BEST MODEL 
results = {
    "Logistic Regression": acc_lr,
    "Decision Tree": acc_dt,
    "Random Forest": acc_rf
}

best_model = max(results, key=results.get)

print("\nBest Model:", best_model)
print("Best Accuracy:", results[best_model])

