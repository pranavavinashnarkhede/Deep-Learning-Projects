
######################################################################
# File Name     : model.py
# Description   : Create and compile CNN model for crack detection
# Author        : Pranav Avinash Narkhede
######################################################################

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Flatten,
    Dense,
    Dropout
)

from config import IMAGE_SIZE


######################################################################
# Function Name : CreateModel
# Description   : Create and compile the CNN model
# Input         : None
# Output        : Compiled CNN model
######################################################################

def CreateModel():

    Model = Sequential([
        
        Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),

        # First Convolutional Block
        Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Second Convolutional Block
        Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Third Convolutional Block
        Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Fourth Convolutional Block
        Conv2D(
            256,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # Flatten Layer
        Flatten(),

        # Fully Connected Layers
        Dense(256, activation="relu"),
        Dropout(0.5),

        Dense(128, activation="relu"),
        Dropout(0.3),

        # Output Layer
        Dense(1, activation="sigmoid")
    ])

    # Compile the model
    Model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return Model
