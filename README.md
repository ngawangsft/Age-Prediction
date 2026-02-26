# Computer Vision Age Prediction for Alcohol Sales Compliance

## Overview
This project predicts the age of customers from photos using computer vision techniques.
It was designed to help Good Seed, a supermarket chain, reduce the risk of selling alcohol to underage customers by providing an automated screening tool at checkout.
Cameras installed at checkout capture images when alcohol is purchased. A deep learning model estimates the customer’s age, allowing staff to flag potentially underage buyers for manual ID verification.

## Business Problem
Selling alcohol to minors can lead to legal penalties and reputational damage. Manual ID checks are effective but time-consuming and inconsistent.

An automated age prediction system helps the store:
- Quickly flag potentially underage buyers
- Reduce human error in ID verification
- Support staff decision-making and compliance enforcement

**Objective** Build a computer vision model that can reliably estimate customer age from images to assist staff in enforcing alcohol laws.

## Highlights and Key Results
- Trained a convolutional neural network using ResNet50 (pretrained on ImageNet)
- Implemented ImageDataGenerator pipelines for efficient batch loading of images
- Explored the dataset, visualized age distributions, and sampled images for quality assessment
- Achieved a best validation MAE of ~6.64 years, suitable for first-pass screening

### Model Performance Summary
| Epoch | Train MAE | Validation MAE | Notes |
|------|-----------|----------------|------|
| 1 | 7.43 | 8.49 | Initial learning |
| 5 | 5.59 | 8.21 | Training improves |
| 8 | 4.74 | 6.72 | Strong validation improvement |
| 13 | 3.74 | 7.25 | Slight overfitting |
| 17 | 3.22 | 6.64 | Best validation performance |
| 20 | 3.18 | 7.65 | Validation fluctuation |

- **Best validation MAE:** ~6.64 years  
- **Final validation MAE:** ~7.65 years

## Final Model
The final model is a ResNet50-based convolutional neural network trained for age regression
- Pretrained ResNet50 backbone for feature extraction
- Global Average Pooling and Dense output layer
- Optimized with Adam optimizer and MSE loss
- Provides a first-pass age estimate for screening purposes, not for strict legal enforcement

## Tools and Technologies
Python, TensorFlow/Keras, ResNet50, pandas, NumPy, Matplotlib/Seaborn, Jupyter Notebook

## Dataset
The dataset is the APPA-REAL database, containing 7,591 images with associated real and apparent age labels.
- Download the dataset here: [APPA-REAL Dataset](https://chalearnlap.cvc.uab.es/dataset/26/description/)
- Place the dataset in the datasets/faces/ folder
- Key files:
    * labels.csv — contains file_name and real_age columns
    * final_files/ — contains all images (train, valid, test)
Note: The dataset is large; use generators (ImageDataGenerator) to load images batch-by-batch to avoid memory issues.

Load the labels in your notebook with:
`df = pd.read_csv('/datasets/faces/labels.csv')`

## How to Run
1) Clone or download the repository.
2) Download the APPA-REAL dataset and place it in datasets/faces/.
3) Open age_prediction.ipynb in Jupyter Notebook or VS Code.
4) Run the notebook cells to replicate the analysis and model results.
