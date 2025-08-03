import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

loaded_model = load_model('stroke_prediction_model.h5')

# Load the test data
X_test = np.load('X_test_scaled.npy')
y_test = np.load('y_test.npy')

# Make predictions
y_pred = loaded_model.predict(X_test)
y_pred_binary = (y_pred > 0.5).astype(int)

print("Predictions:", y_pred_binary)
print("Actual values:", y_test)

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred_binary))