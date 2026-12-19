######################################################################
# File Name     : data_preprocessing.py
# Description   : Validate the surface crack dataset
# Author        : Pranav Avinash Narkhede
######################################################################

import os
import random
import shutil

from config import POSITIVE_FOLDER, NEGATIVE_FOLDER

from config import (
    POSITIVE_FOLDER,
    NEGATIVE_FOLDER,
    PROCESSED_DATASET,
    RANDOM_SEED
)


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


######################################################################
# Function Name : SplitDataset
# Description   : Split dataset into training, validation and testing
# Input         : None
# Output        : Copy images into respective dataset directories
######################################################################

def SplitDataset():

    print("-" * 60)
    print("DATASET SPLITTING")
    print("-" * 60)

    # Check if processed dataset already exists
    if os.path.exists(PROCESSED_DATASET):
        print("Processed dataset already exists.")
        print("Remove it manually before performing a new split.")
        return False

    # Dataset Split Ratios
    TRAIN_RATIO = 0.70
    VALIDATION_RATIO = 0.15

    # Source and Destination Mapping
    folders = {
        POSITIVE_FOLDER: "Crack",
        NEGATIVE_FOLDER: "NoCrack"
    }

    random_generator = random.Random(RANDOM_SEED)

    # Create Dataset Directories
    for split_name in ["train", "validation", "test"]:

        for class_name in ["Crack", "NoCrack"]:

            folder_path = os.path.join(
                PROCESSED_DATASET,
                split_name,
                class_name
            )

            os.makedirs(folder_path, exist_ok=True)

    # Split Images
    for source_folder, class_name in folders.items():

        images = [
            filename
            for filename in os.listdir(source_folder)
            if filename.lower().endswith(IMAGE_EXTENSIONS)
            and os.path.isfile(os.path.join(source_folder, filename))
        ]

        random_generator.shuffle(images)

        total_images = len(images)

        train_count = int(total_images * TRAIN_RATIO)

        validation_count = int(total_images * VALIDATION_RATIO)

        train_images = images[:train_count]

        validation_images = images[
            train_count:train_count + validation_count
        ]

        test_images = images[
            train_count + validation_count:
        ]

        dataset_splits = {
            "train": train_images,
            "validation": validation_images,
            "test": test_images
        }

        # Copy Images into Split Directories
        for split_name, split_images in dataset_splits.items():

            destination_folder = os.path.join(
                PROCESSED_DATASET,
                split_name,
                class_name
            )

            for image_name in split_images:

                source_path = os.path.join(
                    source_folder,
                    image_name
                )

                destination_path = os.path.join(
                    destination_folder,
                    image_name
                )

                shutil.copy2(source_path, destination_path)

            print(
                f"{class_name} - {split_name}: "
                f"{len(split_images)} images"
            )

    print("-" * 60)
    print("Dataset splitting completed successfully.")
    print("-" * 60)

    return True