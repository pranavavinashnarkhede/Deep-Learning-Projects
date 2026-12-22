######################################################################
# File Name     : train.py
# Description   : Train the CNN model for crack detection
# Author        : Pranav Avinash Narkhede
######################################################################

import os

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from config import (
    EPOCHS,
    MODEL_DIR,
    BEST_MODEL_PATH,
    FINAL_MODEL_PATH
)

from data_preprocessing import CreateDataGenerators
from model import CreateModel


######################################################################
# Function Name : TrainModel
# Description   : Train the CNN model using dataset generators
# Input         : None
# Output        : Trained CNN model
######################################################################

def TrainModel():

    # Create model directory if it does not exist
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Create training, validation and testing generators
    TrainGenerator, ValidationGenerator, TestGenerator = CreateDataGenerators()

    # Create CNN model
    Model = CreateModel()

    # Define callbacks
    Callbacks = [

        # Stop training when validation loss stops improving
        EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        ),

        # Save the best model based on validation accuracy
        ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),

        # Reduce learning rate when validation loss stops improving
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=0.00001,
            verbose=1
        )
    ]

    # Train the model
    History = Model.fit(
        TrainGenerator,
        validation_data=ValidationGenerator,
        epochs=EPOCHS,
        callbacks=Callbacks
    )

    # Save the final trained model
    Model.save(FINAL_MODEL_PATH)

    print("\nModel training completed successfully.")

    print("\nBest Model Saved At:")
    print(BEST_MODEL_PATH)

    print("\nFinal Model Saved At:")
    print(FINAL_MODEL_PATH)

    return Model, History


######################################################################
# Main Function
######################################################################

if __name__ == "__main__":

    TrainModel()
