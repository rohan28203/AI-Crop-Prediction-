import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Algorithms
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

# Load Dataset
data = pd.read_csv("../dataset/Crop_recommendation.csv")

# Features and Labels
X = data.drop("label", axis=1)
y = data["label"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models Dictionary
models = {
    "Random Forest": RandomForestClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
    "Logistic Regression": LogisticRegression(max_iter=10000),
    "Naive Bayes": GaussianNB()
}

# Accuracy Storage
accuracies = {}

best_model = None
best_accuracy = 0

# Train and Test Each Model
for name, model in models.items():

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)

    accuracies[name] = accuracy * 100

    print(f"{name} Accuracy: {accuracy*100:.2f}%")

    # Save Best Model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# Save Best Model
joblib.dump(best_model, "model.pkl")

print("\nBest Model Saved Successfully!")

# Plot Accuracy Graph
plt.figure(figsize=(12,6))

# Different Colors
colors = [
    "#4285F4",  # Blue
    "#34A853",  # Green
    "#FBBC05",  # Yellow
    "#EA4335",  # Red
    "#8E44AD",  # Purple
    "#16A085"   # Teal
]

bars = plt.bar(
    accuracies.keys(),
    accuracies.values(),
    color=colors
)

# Add Accuracy Text on Top
for bar in bars:
    yval = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        yval + 0.2,
        f"{yval:.2f}%",
        ha='center',
        fontsize=10,
        fontweight='bold'
    )

plt.xlabel("Machine Learning Algorithms", fontsize=12)
plt.ylabel("Accuracy (%)", fontsize=12)

plt.title(
    "Crop Recommendation Model Accuracy Comparison",
    fontsize=16,
    fontweight='bold'
)

plt.ylim(90, 101)

plt.grid(axis='y', linestyle='--', alpha=0.4)

plt.xticks(rotation=10)

plt.show()