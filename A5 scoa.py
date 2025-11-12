import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ----------------------------
# Step 1: Load Dataset
# ----------------------------
df = pd.read_csv(r"SCOA_A5.csv")

# Ensure correct column names
df = df.rename(columns={
    'date': 'Date',
    'open': 'Open',
    'high': 'High',
    'low': 'Low',
    'close': 'Close',
    'volume': 'Volume'
})

# Sort by date just in case
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

# ----------------------------
# Step 2: Create Target Column
# ----------------------------
df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

# ----------------------------
# Step 3: Feature Selection & Scaling
# ----------------------------
features = df[['Open', 'High', 'Low', 'Close', 'Volume']]
scaler = MinMaxScaler()
X = scaler.fit_transform(features)
y = df['Target'].values

# Remove last row (since shift created NaN target)
X = X[:-1]
y = y[:-1]

# ----------------------------
# Step 4: Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ----------------------------
# Step 5: Build ANN Model
# ----------------------------
model = Sequential()
model.add(Dense(64, input_dim=5, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# ----------------------------
# Step 6: Train the Model
# ----------------------------
history = model.fit(
    X_train, y_train,
    epochs=2,
    batch_size=32,
    verbose=1,
    validation_split=0.1
)

# ----------------------------
# Step 7: Evaluate Model
# ----------------------------
y_pred = (model.predict(X_test) > 0.5).astype("int32")
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"\nModel Accuracy on Test Data: {accuracy:.2f}")
print("Confusion Matrix:")
print(conf_matrix)

# ----------------------------
# Step 8: Visualization 1 — Training Performance
# ----------------------------
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linestyle='--')
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss', linestyle='--')
plt.title('Training Progress: Accuracy and Loss per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.show()

# ----------------------------
# Step 9: Visualization 2 — Predicted vs Actual Trend
# ----------------------------
plt.figure(figsize=(12, 5))
plt.plot(df['Date'].iloc[-len(y_test):], y_test, label='Actual Trend', color='blue', linewidth=2)
plt.plot(df['Date'].iloc[-len(y_test):], y_pred, label='Predicted Trend', color='red', linestyle='--', linewidth=2)
plt.title(f"{df['Name'].iloc[0]} Stock — Actual vs Predicted Trend")
plt.xlabel('Date')
plt.ylabel('Trend (1 = Up, 0 = Down)')
plt.legend()
plt.grid(True)
plt.show()
