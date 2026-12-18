######################################################################
# File Name     : data_preprocessing.py
# Description   : Validate the surface crack dataset
# Author        : Pranav Avinash Narkhede
######################################################################

import os

from config import POSITIVE_FOLDER, NEGATIVE_FOLDER


# Supported Image Extensions
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


######################################################################
# Function Name : ValidateDataset
# Description   : Validate dataset folders and image files
# Input         : None
# Output        : Display dataset information
######################################################################

def ValidateDataset():

    print("-" * 60)
    print("SURFACE CRACK DATASET VALIDATION")
    print("-" * 60)

    folders = {
        "Positive": POSITIVE_FOLDER,
        "Negative": NEGATIVE_FOLDER
    }

    for class_name, folder_path in folders.items():

        if not os.path.exists(folder_path):
            print(f"{class_name} folder does not exist.")
            return False

        images = [
            filename
            for filename in os.listdir(folder_path)
            if filename.lower().endswith(IMAGE_EXTENSIONS)
            and os.path.isfile(os.path.join(folder_path, filename))
        ]

        if len(images) == 0:
            print(f"No images found in {class_name} folder.")
            return False

        print(f"{class_name} Images: {len(images)}")

    print("-" * 60)
    print("Dataset validation completed successfully.")
    print("-" * 60)

    return True