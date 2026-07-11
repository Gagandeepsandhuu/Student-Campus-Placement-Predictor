# import lib
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier


# create dataset using dataframe
np.random.seed(42)

n = 10000

data = pd.DataFrame({
    'ssc_marks': np.random.randint(50, 100, n),
    'hsc_marks': np.random.randint(50, 100, n),
    'degree_marks': np.random.randint(50, 100, n),
    'cgpa': np.round(np.random.uniform(5.0, 10.0, n), 2),

    'coding_skill': np.random.randint(1, 10, n),
    'communication': np.random.randint(1, 10, n),
    'aptitude_score': np.random.randint(40, 100, n),
    'technical_skill': np.random.randint(1, 10, n),

    'internships': np.random.randint(0, 4, n),
    'projects': np.random.randint(1, 6, n),
    'certifications': np.random.randint(0, 5, n),

    'attendance': np.random.randint(60, 100, n),
    'backlogs': np.random.randint(0, 5, n),

    'leadership': np.random.randint(1, 10, n),
    'extracurricular': np.random.randint(0, 5, n)
})

# Placement logic
data['placement_status'] = (
    (data['degree_marks'] > 65) &
    (data['cgpa'] > 6.5) &
    (data['coding_skill'] > 5) &
    (data['aptitude_score'] > 60) &
    (data['communication'] > 5) &
    (data['backlogs'] <= 2)
).astype(int)

print("Dataset Created ")

# correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# split data
X = data.drop(columns=['placement_status'])
y = data['placement_status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=20),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200)
}

# test and evaluate
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    results[name] = acc
    print(f"{name} Accuracy: {acc}")

# best model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print(" BEST MODEL:", best_model_name)
print(" BEST ACCURACY:", results[best_model_name])

# confusion matrix
y_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# feature importance
if hasattr(best_model, "feature_importances_"):
    importance = best_model.feature_importances_
    features = X.columns

    feat_df = pd.DataFrame({
        'Feature': features,
        'Importance': importance
    }).sort_values(by='Importance', ascending=False).head(10)

    plt.figure()
    plt.barh(feat_df['Feature'], feat_df['Importance'])
    plt.title("Top Feature Importance")
    plt.gca().invert_yaxis()
    plt.show()




test_samples = pd.DataFrame([
    [85,88,90,8.5,8,7,80,8,2,4,2,85,0,7,3],
    [60,55,58,5.5,3,4,50,4,0,2,0,65,4,3,1],
    [70,72,68,6.8,6,6,65,6,1,3,1,75,1,5,2],
    [92,90,95,9.2,9,8,90,9,3,5,4,95,0,8,4]
], columns=X.columns)

predictions = best_model.predict(test_samples)

print("test samples")
for i, pred in enumerate(predictions):
    print(f"Student {i+1} →", "Placed " if pred == 1 else "Not Placed ")



pickle.dump(best_model, open("best_placement_model.pkl", "wb"))

print("\nModel Saved Successfully ")