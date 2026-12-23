import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from tensorflow.keras.models import load_model
from preprocessing import load_data


def evaluate_model(model, test_generator):
    if test_generator.samples == 0:
        print("No test images found. Evaluation skipped.")
        return

    predictions = model.predict(test_generator, verbose=1)

    if not hasattr(test_generator, 'classes') or test_generator.classes is None:
        print("Test generator has no class labels. Evaluation skipped.")
        return

    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')

    print("\nModel Results")
    print("------------------------------------------------")
    print("accuracy :", accuracy)
    print("precision:", precision)
    print("recall   :", recall)
    print("f1_score :", f1)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.show()

    print("\nClassification Report\n")
    print(classification_report(
        y_true,
        y_pred,
        target_names=list(test_generator.class_indices.keys())
    ))


if __name__ == "__main__":
    model = load_model("plant_disease_model.h5")
    _, _, test_generator = load_data()
    evaluate_model(model, test_generator)