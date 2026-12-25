# Surface Crack Detection using CNN

## Project Overview

This project uses a Convolutional Neural Network (CNN) to detect cracks in images of concrete surfaces.

The model classifies images into two categories:
- **Crack:** Image contains a crack.
- **NoCrack:** Image does not contain a crack.

The project includes dataset validation, preprocessing, CNN model training, model evaluation, and single-image prediction.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Scikit-learn
- Matplotlib

## Dataset Information

The dataset contains 40,000 images.

| Class | Number of Images |
|---|---:|
| Positive (Crack) | 20,000 |
| Negative (NoCrack) | 20,000 |
| Total | 40,000 |

The dataset is divided into:

| Dataset | Percentage | Images |
|---|---:|---:|
| Training | 70% | 28,000 |
| Validation | 15% | 6,000 |
| Testing | 15% | 6,000 |

The dataset is not included in this repository.

## CNN Architecture

The CNN model consists of:

- Four Convolutional Blocks
- Batch Normalization
- Max Pooling
- Flatten Layer
- Fully Connected Layers
- Dropout
- Sigmoid Output Layer

### Model Configuration

| Parameter | Value |
|---|---|
| Image Size | 128 × 128 |
| Batch Size | 32 |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Activation Function | ReLU |
| Output Activation | Sigmoid |
| Classification | Binary |

## Model Evaluation

The model was evaluated using 6,000 unseen test images.

| Metric | Result |
|---|---:|
| Test Accuracy | 99.10% |
| Test Loss | 0.0359 |

### Confusion Matrix

| Actual / Predicted | Crack | NoCrack |
|---|---:|---:|
| Crack | 2958 | 42 |
| NoCrack | 12 | 2988 |

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Crack | 1.00 | 0.99 | 0.99 |
| NoCrack | 0.99 | 1.00 | 0.99 |

## Project Structure

```text
Deep-Learning-Projects/
│
├── dataset/
│   ├── Positive/
│   ├── Negative/
│   └── Processed_CrackDataset/
│
├── models/
│   ├── Best_Crack_Detection_Model.keras
│   └── Final_Crack_Detection_Model.keras
│
├── results/
│
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
cd src
python train.py
```

### 3. Evaluate the Model

```bash
python evaluate.py
```

### 4. Predict a Single Image

```bash
python predict.py
```

Enter the image path when prompted.

Example:

```text
/mnt/d/Deep-Learning-Projects/dataset/Positive/00001.jpg
```

## Applications

- Concrete crack detection
- Infrastructure inspection
- Building maintenance
- Structural health monitoring

## Author

Pranav Avinash Narkhede