import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


df = pd.read_csv("E:\iris-ml-model\Iris.csv")


if "Id" in df.columns:
    df = df.drop("Id", axis=1)


X = df.drop("Species", axis=1)
y = df["Species"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


with open("iris_model.pkl", "wb") as file:
    pickle.dump(model, file)


with open("iris_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)


sample_prediction = loaded_model.predict([[5.1, 3.5, 1.4, 0.2]])
print("Predicted Class:", sample_prediction[0])
