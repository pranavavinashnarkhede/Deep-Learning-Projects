######################################################################
# File Name     : evaluate.py
# Description   : Evaluate the trained CNN model
# Author        : Pranav Avinash Narkhede
######################################################################

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from config import FINAL_MODEL_PATH
from data_preprocessing import CreateDataGenerators


######################################################################
# Function Name : EvaluateModel
# Description   : Evaluate CNN model using test dataset
# Input         : None
# Output        : Evaluation metrics
######################################################################

def EvaluateModel():

    # Load the trained model
    Model = load_model(FINAL_MODEL_PATH)

    # Create dataset generators
    TrainGenerator, ValidationGenerator, TestGenerator = CreateDataGenerators()

    # Evaluate model on test dataset
    TestLoss, TestAccuracy = Model.evaluate(
        TestGenerator,
        verbose=1
    )

    # Generate predictions
    Predictions = Model.predict(TestGenerator)

    # Convert probabilities into class labels
    PredictedClasses = (Predictions > 0.5).astype(int).flatten()

    # Get actual class labels
    ActualClasses = TestGenerator.classes

    # Calculate accuracy
    Accuracy = accuracy_score(
        ActualClasses,
        PredictedClasses
    )

    # Generate confusion matrix
    ConfusionMatrix = confusion_matrix(
        ActualClasses,
        PredictedClasses
    )

    # Generate classification report
    ClassificationReport = classification_report(
        ActualClasses,
        PredictedClasses,
        target_names=list(TestGenerator.class_indices.keys())
    )

    # Display evaluation results
    print("\n" + "-" * 60)
    print("CNN MODEL EVALUATION")
    print("-" * 60)

    print("\nTest Loss:", TestLoss)
    print("Test Accuracy:", TestAccuracy)

    print("\nCalculated Accuracy:", Accuracy)

    print("\nConfusion Matrix:")
    print(ConfusionMatrix)

    print("\nClassification Report:")
    print(ClassificationReport)

    print("-" * 60)


######################################################################
# Main Function
######################################################################

if __name__ == "__main__":

    EvaluateModel()
