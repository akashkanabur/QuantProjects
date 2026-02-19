import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import xgboost as xgb
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. LSTM model will not work.")

class MarketRegimeModel:
    def __init__(self, model_type='rf'):
        self.model_type = model_type
        self.model = None
        
    def train(self, X_train, y_train):
        print(f"Training {self.model_type} model...")
        
        if self.model_type == 'rf':
            self.model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
            self.model.fit(X_train, y_train)
            
        elif self.model_type == 'lr':
            self.model = LogisticRegression(random_state=42)
            self.model.fit(X_train, y_train)
            
        elif self.model_type == 'xgb':
            self.model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
            self.model.fit(X_train, y_train)
            
        elif self.model_type == 'lstm':
            if not TF_AVAILABLE:
                print("Skipping LSTM: TensorFlow not installed.")
                return

            # Reshape X for LSTM: [samples, time steps, features]
            # We assume X_train is passed as 3D or we adhere to a sliding window before calling train
            # For simplicity here, we assume X_train is 2D and we reshape it as 1 timestep
            X_train_reshaped = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
            
            self.model = Sequential()
            self.model.add(LSTM(50, return_sequences=True, input_shape=(1, X_train.shape[1])))
            self.model.add(Dropout(0.2))
            self.model.add(LSTM(50))
            self.model.add(Dropout(0.2))
            self.model.add(Dense(1, activation='sigmoid'))
            
            self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            self.model.fit(X_train_reshaped, y_train, epochs=10, batch_size=32, verbose=1)
            
    def predict(self, X_test):
        if self.model_type == 'lstm':
            X_test_reshaped = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))
            probs = self.model.predict(X_test_reshaped)
            return (probs > 0.5).astype(int).flatten()
        else:
            return self.model.predict(X_test)
            
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        return {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'Confusion Matrix': cm
        }
