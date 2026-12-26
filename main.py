from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

dataset = load_iris()
print(dataset.feature_names)
print(dataset.target_names)
print(dataset.data.shape)
print(dataset.DESCR)


x, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33)

model = LogisticRegression().fit(x_train, y_train)
preditions = model.predict(x_test)

predicted_values = [predicted for predicted, y in zip(preditions, y_test) if predicted == y]
print(f"Correct answers: {len(predicted_values)} over {len(y_test)}")
print(f"Accuracy: {accuracy_score(preditions, y_test)}")
print(f"Confusion matrix:\n {confusion_matrix(preditions, y_test)}")
print(classification_report(preditions, y_test))

print(model.predict_proba(x_test))
