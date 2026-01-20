import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv("fer2013.csv")

# 2. Convert pixels to images
pixels = df['pixels'].apply(lambda x: np.array(x.split(), dtype="float32"))
X = np.stack(pixels).reshape(-1, 48, 48, 1) / 255.0
y = to_categorical(df['emotion'], num_classes=7)

# 3. Train / Val / Test split
X_train = X[df['Usage'] == 'Training']
y_train = y[df['Usage'] == 'Training']

X_val = X[df['Usage'] == 'PublicTest']
y_val = y[df['Usage'] == 'PublicTest']

X_test = X[df['Usage'] == 'PrivateTest']
y_test = y[df['Usage'] == 'PrivateTest']

print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)

# 4. CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 5. Train
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[early_stop]
)

# 6. Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", test_acc)

# 7. Save model
model.save("emotion_model.h5")
print("✅ Model saved as emotion_model.h5")

# 8. Plot performance
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title("Accuracy")
plt.show()

plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title("Loss")
plt.show()
