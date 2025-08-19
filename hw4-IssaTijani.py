
# HW4 - Car Price Prediction using Neural Network
**Name:** Issa Tijani  
**Course:** [Your Course Name]  
**Term:** Spring 2025  

---

## Overview
This project implements a feedforward neural network from scratch to predict car prices using a dataset of 5,512 vehicles. The purpose was to apply data preparation skills and neural network modeling without the use of machine learning libraries.

---

## Methodology & Strategy
The strategy involved:
- Cleaning the raw dataset (handling string values, currency conversion, missing values, etc.)
- Converting prices from rupees to USD
- Encoding categorical features and normalizing numerical values
- Implementing a neural network with one hidden layer
- Training using batch gradient descent
- Saving model parameters and visualizing the training loss

---

## Implementation
Key steps in the Python implementation include:
- Feature extraction and conversion:
  - `Car Prices`: Converted from rupees (lakh/crore) to USD
  - `kms Driven`, `Engine`, `Seats`: Extracted as numerical values
  - `Ownership`: Encoded as ordinal values
  - `Fuel Type`, `Transmission`: One-hot encoded
- Normalization: Used `MinMaxScaler` for both features and target
- Network architecture: 12 input features → 8 hidden neurons → 1 output
- Sigmoid function used for activation
- Trained for 1,000 iterations with a learning rate of 0.1

---

## Results
- **Final MSE** after training: *[See log file]*
- **Final structure**: 12-8-1 (Input-Hidden-Output)
- **Training error plot**:
  ![](TrainingErrorPlot.png)

---

## Discussion
The model was able to learn the pricing pattern from the dataset despite being a shallow neural network. The training error showed convergence and the model was capable of making predictions on unseen data.

---

## Conclusion
This assignment successfully demonstrated a neural network implementation from scratch along with data preprocessing, training loop, evaluation, and prediction.

---

## References
- Python Documentation: `numpy`, `pandas`, `matplotlib`
- Dataset: Car Price.csv
- Lecture notes: Neural Network Algorithms and Feedforward Architecture
