import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the Dataset
# We use the dataset built into scikit-learn as mentioned in your task description
iris = load_iris()
data = pd.DataFrame(data=iris.data, columns=iris.feature_names)
data['species'] = iris.target

# Mapping target integers to species names for clarity
# 0: setosa, 1: versicolor, 2: virginica
data['species'] = data['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("First 5 rows of the dataset:")
print(data.head())

# 2. Data Preprocessing
# Separate features (X) and target (y)
X = iris.data
y = iris.target  # We use the original integers for training

# Split the data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Model Training
# Initialize and train the Logistic Regression model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 4. Model Evaluation
# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 5. Prediction on New Data (Example)
# Let's predict a random flower with measurements: [Sepal L, Sepal W, Petal L, Petal W]
new_flower = [[5.1, 3.5, 1.4, 0.2]] 
prediction = model.predict(new_flower)
predicted_species = iris.target_names[prediction][0]

print(f"Prediction for new flower {new_flower}: {predicted_species}")