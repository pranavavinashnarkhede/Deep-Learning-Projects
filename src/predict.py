######################################################################
# File Name     : predict.py
# Description   : Predict crack detection for a single image
# Author        : Pranav Avinash Narkhede
######################################################################

import os

import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

from config import IMAGE_SIZE, FINAL_MODEL_PATH


######################################################################
# Function Name : PredictImage
# Description   : Predict whether an image contains a crack
# Input         : Image path
# Output        : Predicted class and confidence
######################################################################

def PredictImage(ImagePath):

    # Check whether the image exists
    if not os.path.exists(ImagePath):

        print("Error: Image file not found.")
        return

    # Load the trained model
    Model = load_model(FINAL_MODEL_PATH)

    # Load and resize the image
    Image = load_img(
        ImagePath,
        target_size=(IMAGE_SIZE, IMAGE_SIZE)
    )

    # Convert image into array
    ImageArray = img_to_array(Image)

    # Normalize pixel values
    ImageArray = ImageArray / 255.0

    # Add batch dimension
    ImageArray = np.expand_dims(ImageArray, axis=0)

    # Predict the image
    Prediction = Model.predict(ImageArray, verbose=0)[0][0]

    # Determine predicted class
    if Prediction >= 0.5:

        PredictedClass = "NoCrack"
        Confidence = Prediction * 100

    else:

        PredictedClass = "Crack"
        Confidence = (1 - Prediction) * 100

    # Display prediction result
    print("\n" + "-" * 50)
    print("CRACK DETECTION RESULT")
    print("-" * 50)

    print("Image Path       :", ImagePath)
    print("Predicted Class  :", PredictedClass)
    print("Confidence       :", f"{Confidence:.2f}%")

    print("-" * 50)

    return PredictedClass, Confidence


######################################################################
# Main Function
######################################################################

if __name__ == "__main__":

    ImagePath = input("Enter image path: ")

    PredictImage(ImagePath)
