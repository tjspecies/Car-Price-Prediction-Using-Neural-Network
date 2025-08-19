# Car Price Prediction Using Neural Network

Overview: This project develops a feedforward neural network (from scratch in Python with NumPy and Matplotlib) to predict used car prices based on multiple attributes. The dataset contains 5,512 car listings with features such as model, kilometers driven, fuel type, transmission, ownership, year, engine size, and seats. The pipeline covers full data preprocessing (currency conversion, numeric parsing, categorical encoding, normalization, missing/duplicate handling), model training, evaluation, and prediction.

# Dataset
File: Car Price.csv
Samples: 5,512
Features: 12 (after preprocessing)
Target: Car price (USD, normalized)

# Data Preprocessing
Converted prices from Rupees (Lakh/Crore) → USD.
Cleaned and parsed kms, engine size, seats, and ownership.
One-hot encoded categorical variables (fuel type, transmission).
Removed missing/invalid rows and duplicates.
Normalized all features and target using Min-Max scaling.
Split into 80% training / 20% testing.
Model Architecture
Input Layer: 12 features
Hidden Layer: 8 neurons, sigmoid activation
Output Layer: 1 neuron (predict normalized price)
Training: Batch Gradient Descent
Loss Function: Mean Squared Error (MSE)
Learning Rate: 0.00001
Epochs: 10,000

# Implementation
Forward and backward propagation coded manually.
Weights and biases updated with gradient descent.
Training error logged at each epoch.
Artifacts generated:
TrainingErrorPlot.png – learning curve

NNCarPriceParameters.txt – weights, biases, hyperparameters, final MSE
Prediction function for new inputs

# Results
Training Error: MSE reduced from 0.0591 → 0.0091 over 10,000 epochs.
Sample Prediction: $12,470.17 vs actual $12,081.93 (error: $388.24, 3.21%).

# Test Performance:
MAE = $15,287.28
RMSE = $23,392.92
R² = -0.05 (indicating weak generalization).

# Discussion
Model learned effectively on training data with strong convergence. Prediction on individual samples showed small error. However, generalization on test data was poor, suggesting overfitting or underpowered architecture. Improvements could include deeper architectures, ReLU activation, regularization, or cross-validation.

# Conclusion

This project demonstrates the full cycle of building a predictive neural network from raw data preprocessing to model evaluation—without high-level ML libraries. While training accuracy was strong, poor test performance highlighted the importance of generalization. The project reinforced key concepts in neural network design, training, and evaluation.

# References

Python Docs: NumPy, Matplotlib
Course Lecture Notes (Neural Networks & Backpropagation)
Gradient Descent – Wikipedia
Nielsen, M. (2015). Neural Networks and Deep Learning
