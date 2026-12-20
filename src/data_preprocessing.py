######################################################################
# File Name     : data_preprocessing.py
# Description   : Dataset validation, splitting and preprocessing
# Author        : Pranav Avinash Narkhede
######################################################################

import os
import random
import shutil

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    POSITIVE_FOLDER,
    NEGATIVE_FOLDER,
    PROCESSED_DATASET,
    RANDOM_SEED,
    IMAGE_SIZE,
    BATCH_SIZE,
    TRAIN_DIR,
    VALIDATION_DIR,
    TEST_DIR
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


######################################################################
# Function Name : CreateDataGenerators
# Description   : Create generators for training, validation and testing
# Input         : None
# Output        : Training, validation and testing generators
######################################################################

def CreateDataGenerators():

    print("-" * 60)
    print("CREATING DATA GENERATORS")
    print("-" * 60)

    # Training Data Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )

    # Validation Data Preprocessing
    validation_datagen = ImageDataGenerator(
        rescale=1.0 / 255
    )

    # Testing Data Preprocessing
    test_datagen = ImageDataGenerator(
        rescale=1.0 / 255
    )

    # Training Generator
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary"
    )

    # Validation Generator
    validation_generator = validation_datagen.flow_from_directory(
        VALIDATION_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False
    )

    # Testing Generator
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False
    )

    print("-" * 60)
    print("Data generators created successfully.")
    print("-" * 60)

    return train_generator, validation_generator, test_generator