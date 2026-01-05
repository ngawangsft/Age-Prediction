# Computer Vision Age Prediction for Alcohol Sales Compliance

## Project Overview
This project focuses on predicting the **age of customers from photos** using computer vision techniques. The goal is to help **Good Seed**, a supermarket chain, reduce the risk of selling alcohol to underage customers by using automated age estimation as a **screening tool** at checkout.

Cameras installed at checkout capture images when alcohol is purchased. A deep learning model estimates the customer’s age, allowing staff to flag potentially underage buyers for manual ID verification.

---

## Business Problem
Selling alcohol to minors can lead to legal penalties and reputational damage. Manual ID checks are effective but time-consuming and inconsistent.

**Objective:**  
Evaluate whether a computer vision model can reliably estimate customer age from images to assist staff in enforcing alcohol laws.

---

## Dataset
- Images of people with labeled ages
- Data split into training and validation sets
- Images processed using generators for efficient loading

---

## Tools & Technologies
- **Python**
- **TensorFlow / Keras**
- **ResNet50 (pretrained on ImageNet)**
- **pandas, NumPy**
- **Matplotlib / Seaborn**
- **Jupyter Notebook**

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Examined dataset size and structure
- Reviewed age distribution
- Visualized sample images to understand lighting, pose, and variability

### 2. Data Preprocessing
- Normalized image pixel values
- Used `ImageDataGenerator` for train/validation splitting
- Applied data loading pipelines for efficient training

### 3. Model Architecture
A convolutional neural network using **ResNet50** as a backbone:

- Pretrained ResNet50 (feature extraction)
- Global Average Pooling
- Dense output layer for age regression
- Optimized using **Adam optimizer**
- Loss function: **Mean Squared Error (MSE)**
- Evaluation metric: **Mean Absolute Error (MAE)**

```python
ResNet50 (ImageNet weights)
→ GlobalAveragePooling2D
→ Dense(1, activation='relu')
```

## Model Training
- Trained for 20 epochs using a GPU-trained model
- Monitored training and validation MAE
- Evaluated learning trends and overfitting behavior

## Results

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

## Interpretation
- The model predicts age with an average error of approximately **6–7 years**
- Performance improves significantly during early and mid training epochs
- Slight overfitting appears in later epochs
- Suitable as a screening system, not full automation


## Conclusion
This project demonstrates that computer vision can meaningfully assist retail operations by estimating customer age from images. While the current model is not accurate enough for strict legal enforcement, it provides strong value as an automated first-pass filter when paired with manual ID verification, improving efficiency and compliance.

