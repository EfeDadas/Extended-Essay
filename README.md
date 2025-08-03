# Stroke Prediction Neural Network Model


##  Model Architecture

- **Input Layer**: 256 neurons with BatchNormalization
- **Hidden Layers**: 128 → 64 → 32 neurons with LeakyReLU activation
- **Output Layer**: 1 neuron with sigmoid activation
- **Regularization**: Dropout layers and L2 regularization
- **Optimizer**: Adam with learning rate 0.0005

##  Key Features

### Data Preprocessing
- Handles missing values (BMI)
- Encodes categorical variables
- Feature engineering with interaction terms
- Feature scaling using StandardScaler
- SMOTE for class balancing

### Feature Engineering
- Age × Blood Pressure interaction
- BMI × Age interaction
- Glucose × Blood Pressure interaction
- Additional triple interaction features
- Feature weighting based on importance

### Class Imbalance Handling
- SMOTE oversampling for minority class
- Class weights for training
- Lower prediction threshold (0.3)

##  Model Performance

The model includes comprehensive evaluation metrics:
- Accuracy, Precision, Recall
- Confusion Matrix visualization
- Classification Report heatmap
- Feature importance analysis

##  Usage

### Training the Model
```bash
python Main.py
```

### Testing the Model
```bash
python TestModel.py
```

##  File Structure

- `Main.py` - Complete training pipeline
- `TestModel.py` - Model testing and evaluation
- `README.md` - Project documentation
- `.gitignore` - Git ignore rules

##  Dependencies

- TensorFlow/Keras
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib
- Seaborn

##  Technical Details

### Data Features
- Age, BMI, Glucose levels
- Blood pressure, Heart disease
- Smoking status, Work type
- Gender, Marital status
- Residence type

### Model Improvements
- BatchNormalization for stable training
- LeakyReLU for better gradient flow
- Dropout for regularization
- Early stopping to prevent overfitting
- Learning rate scheduling

##  Results

The model generates:
- Trained model file (`stroke_prediction_model.h5`)
- Confusion matrix visualization
- Classification report heatmap
- Detailed metrics text file

