import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import pickle
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------------------------------------
# Load dataset
# -----------------------------------------------------------
def load_dataset():
    if not os.path.exists("content/X.npy") or not os.path.exists("content/y.npy"):
        raise RuntimeError(" Dataset not found. Run data_downloader.py first.")

    X = np.load("content/X.npy")
    y = np.load("content/y.npy")

    print("\n========================")
    print(" Dataset Loaded")
    print("========================")
    print("Samples :", len(X))
    print("Features:", X.shape[1])
    print("Unique labels:", len(set(y)))

    return X, y


# -----------------------------------------------------------
# Build DNN model
# -----------------------------------------------------------
def build_model(input_dim, num_classes):
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.4),

        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),

        Dense(64, activation='relu'),
        Dropout(0.25),

        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# -----------------------------------------------------------
# Train + Evaluate
# -----------------------------------------------------------
def train_and_test():
    X, y = load_dataset()

    # Encode labels
    print("\nEncoding labels...")
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Save label encoder
    with open("content/label_encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)

    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    with open("content/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Build model
    model = build_model(input_dim=X.shape[1], num_classes=len(encoder.classes_))

    # Checkpoints
    checkpoint = ModelCheckpoint(
        "content/emotion_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # Train
    print("\nTraining started...\n")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )

    # Save final model
    model.save("content/final_emotion_model.keras")

    print("\nModel training completed!")
    print("Saved model to content/emotion_model.keras")

    # Evaluate
    print("\nEvaluating on test data...")
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)

    print("\nAccuracy:", accuracy_score(y_test, y_pred_classes))
    print("\nClassification Report:\n", classification_report(y_test, y_pred_classes))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_classes)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=encoder.classes_,
                yticklabels=encoder.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Emotion Classification - Confusion Matrix")
    plt.show()


# -----------------------------------------------------------
# Prediction Function
# -----------------------------------------------------------
def predict_emotion(mfcc_vector):
    """
    Use this for live prediction.
    Input: MFCC vector shape (40,)
    """

    # Load model
    model = tf.keras.models.load_model("content/emotion_model.keras")

    # Load encoder + scaler
    with open("content/label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    with open("content/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    mfcc_scaled = scaler.transform([mfcc_vector])
    pred = model.predict(mfcc_scaled)
    emotion = encoder.classes_[np.argmax(pred)]

    return emotion


# -----------------------------------------------------------
# Run Script
# -----------------------------------------------------------
if __name__ == "__main__":
    train_and_test()
