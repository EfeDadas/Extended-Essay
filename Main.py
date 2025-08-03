import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from tensorflow.keras.regularizers import l2
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Load the data
data = pd.read_csv("healthcare-dataset-stroke-data.csv")

# 1. Data Exploration
print("Dataset Info:")
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())

# 2. Data Preprocessing
# Handle missing values
data['bmi'].fillna(data['bmi'].mean(), inplace=True)

# Convert 'gender' to numerical (drop 'Other' as it's typically a very small category)
data = data[data['gender'] != 'Other']

# Initialize label encoders for categorical variables
le_gender = LabelEncoder()
le_marriage = LabelEncoder()
le_work = LabelEncoder()
le_residence = LabelEncoder()
le_smoking = LabelEncoder()

# Encode categorical variables
data['gender'] = le_gender.fit_transform(data['gender'])
data['ever_married'] = le_marriage.fit_transform(data['ever_married'])
data['work_type'] = le_work.fit_transform(data['work_type'])
data['Residence_type'] = le_residence.fit_transform(data['Residence_type'])
data['smoking_status'] = le_smoking.fit_transform(data['smoking_status'])

# Feature Engineering
data['age_bp'] = data['age'] * data['hypertension']
data['bmi_age'] = data['bmi'] * data['age'] / 100
data['glucose_bp'] = data['avg_glucose_level'] * data['hypertension']

# Add new interaction features based on important features
data['age_glucose'] = data['age'] * data['avg_glucose_level'] / 100
data['age_heart'] = data['age'] * data['heart_disease']
data['bmi_glucose'] = data['bmi'] * data['avg_glucose_level'] / 100

# Create feature importance weights
feature_weights = {
    'age': 2.0,
    'bmi_age': 2.0,
    'avg_glucose_level': 2.0,
    'bmi': 1.5,
    'heart_disease': 1.2,
    'hypertension': 1.2,
    'age_glucose': 1.5,
    'age_heart': 1.2,
    'bmi_glucose': 1.5,
    'smoking_status': 1.0,
    'ever_married': 0.5,
    'gender': 0.5,
    'work_type': 0.5,
    'Residence_type': 0.5
}

# Drop less important features
data = data.drop(['id'], axis=1)

# Separate features and target
X = data.drop('stroke', axis=1)
y = data['stroke']

# Apply feature weights to the data
for feature, weight in feature_weights.items():
    if feature in X.columns:
        X[feature] = X[feature] * weight

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Apply SMOTE to balance the training data ( Create synthetic data of stroke patients )
try:
    print("\nApplying SMOTE for class balancing...")
    # Ensure we have enough samples for k_neighbors
    n_minority = sum(y_train == 1)
    k_neighbors = min(5, n_minority - 1)  # Ensure k_neighbors is less than n_minority
    
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    print("SMOTE successfully applied!")
except Exception as e:
    print(f"Warning: SMOTE failed with error: {e}")
    print("Proceeding with original imbalanced data...")
    X_train_balanced = X_train_scaled
    y_train_balanced = y_train

# Calculate class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))

print("\nPreprocessing completed!")
print("Training set shape:", X_train_balanced.shape)
print("Testing set shape:", X_test_scaled.shape)

# Save preprocessed data for later use
np.save('X_train_scaled.npy', X_train_scaled)
np.save('X_test_scaled.npy', X_test_scaled)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

# Modified Neural Network Model with attention to important features
model = Sequential([
    BatchNormalization(input_shape=(X_train_balanced.shape[1],)),
    
    # First layer - larger for important features
    Dense(256, kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    LeakyReLU(alpha=0.1),
    Dropout(0.4),
    
    # Second layer - focused processing
    Dense(128, kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    LeakyReLU(alpha=0.1),
    Dropout(0.3),
    
    # Third layer - feature combination
    Dense(64, kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    LeakyReLU(alpha=0.1),
    Dropout(0.2),
    
    # Fourth layer - final processing
    Dense(32, kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    LeakyReLU(alpha=0.1),
    
    Dense(1, activation='sigmoid')
])

# Compile with modified learning rate
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
)

# Print model summary
print("\nModel Architecture:")
model.summary()

# Train the Model with modified parameters
history = model.fit(
    X_train_balanced,
    y_train_balanced,
    epochs=150,  
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weight_dict,
    verbose=1,
    callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=0.00001
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
    ]
)

# 5. Evaluate the Model
test_loss, test_accuracy, test_precision, test_recall = model.evaluate(X_test_scaled, y_test, verbose=0)
print("\nTest Accuracy:", test_accuracy)

# Make predictions
y_pred = model.predict(X_test_scaled)
y_pred_binary = (y_pred > 0.3).astype(int)  # Low threshold

# Print classification report
print("\nClassification Report:")
report = classification_report(y_test, y_pred_binary)
print(report)

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred_binary)

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png', bbox_inches='tight', dpi=300)
plt.close()

# Create classification report visualization
plt.figure(figsize=(10, 6))
report_dict = classification_report(y_test, y_pred_binary, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df = report_df.drop('support', axis=1)  # Remove support column for better visualization
sns.heatmap(report_df[['precision', 'recall', 'f1-score']].iloc[:-2], # Remove accuracy and avg rows
            annot=True, 
            fmt='.2f',
            cmap='RdYlGn',
            vmin=0, 
            vmax=1)
plt.title('Classification Report Heatmap')
plt.savefig('classification_report.png', bbox_inches='tight', dpi=300)
plt.close()

# Save model metrics to a text file
with open('model_metrics.txt', 'w') as f:
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\n\nModel Architecture:\n")
    model.summary(print_fn=lambda x: f.write(x + '\n'))

# Save the model
model.save('stroke_prediction_model.h5')
print("\nModel saved as 'stroke_prediction_model.h5'")
print("Visualizations saved as 'confusion_matrix.png' and 'classification_report.png'")
print("Detailed metrics saved in 'model_metrics.txt'")