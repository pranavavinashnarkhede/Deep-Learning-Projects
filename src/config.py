######################################################################
# File Name     : config.py
# Description   : Configuration settings for Surface Crack Detection
# Author        : Pranav Avinash Narkhede
######################################################################

import os
import random
import numpy as np
import tensorflow as tf

# Project Configuration
PROJECT_NAME = "Surface Crack Detection using CNN"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset Configuration
ORIGINAL_DATASET = os.path.join(BASE_DIR, "dataset", "CrackDataset")

POSITIVE_FOLDER = os.path.join(ORIGINAL_DATASET, "Positive")
NEGATIVE_FOLDER = os.path.join(ORIGINAL_DATASET, "Negative")

PROCESSED_DATASET = os.path.join(BASE_DIR, "dataset", "Processed_CrackDataset")

TRAIN_DIR = os.path.join(PROCESSED_DATASET, "train")
VALIDATION_DIR = os.path.join(PROCESSED_DATASET, "validation")
TEST_DIR = os.path.join(PROCESSED_DATASET, "test")

# Model Configuration
IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15

# Reproducibility Configuration
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Model Saving Configuration
MODEL_DIR = os.path.join(BASE_DIR, "models")

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR, "Best_Crack_Detection_Model.keras"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR, "Final_Crack_Detection_Model.keras"
)

# Results Configuration
RESULTS_DIR = os.path.join(BASE_DIR, "results")