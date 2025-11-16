import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns



# 1. Load the dataset
df = pd.read_csv("data.csv")  

# 2. Basic info
print("Shape:", df.shape)


print("\nLabel distribution:")
print(df['label'].value_counts())


y_raw = df['label']   # original string labels like "blues", "rock", ...

le = LabelEncoder()
y = le.fit_transform(y_raw)   # convert to 0..9
print("\nClasses:", le.classes_)

# X: all numeric feature columns except filename and label
feature_cols = [col for col in df.columns if col not in ['filename', 'label']]
X = df[feature_cols]

print("\nNumber of features:", len(feature_cols))
print("First 5 rows of features:")
print(X.head())

# ----- Train / Test split -----
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nTrain/Test shapes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

#classifiers
models = {
    # K-Nearest Neighbors
    "KNN (k=5)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5))
    ]),

    # Naive Bayes 
    "GaussianNB": GaussianNB(),

    # Decision Tree 
    "DecisionTree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        random_state=42
    ),

    # Linear SVM 
    "LinearSVC": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(random_state=42))
    ]),

    # SVM rbf 
    "SVC (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))
    ]),

    # ANN 
    "MLPClassifier": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(100,),  
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=42
        ))
    ]),

    # Ensemble
    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42
    )
}
# train
results = []

for name, model in models.items():
    print("=" * 60)
    print(f"Training model: {name}")

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
  

    results.append((name, acc))

    print(f"Accuracy: {acc:.4f}")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))


#summary
print("\nSummary of all models (Accuracy):")
for name, acc in results:
    print(f"{name:15s}  Accuracy = {acc:.4f}")
