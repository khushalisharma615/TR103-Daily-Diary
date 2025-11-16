import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import img_to_array
import tensorflow as tf

# --------------------
# CONFIGURATION
# --------------------
IMG_SIZE = 64       # pixels (width & height)
MODEL_FILE = "asl_sign_model.h5"


# --------------------
# DATA HANDLING
# --------------------
def prepare_dataset(path_to_data):
    """
    Reads images from class-labeled folders and prepares X (features) and y (labels).
    Expected folder structure:
    dataset/
       A/
         img1.jpg
         img2.jpg
       B/
         img1.jpg
    """
    feature_list = []
    label_list = []
    class_names = sorted(os.listdir(path_to_data))

    for idx, class_name in enumerate(class_names):
        folder_path = os.path.join(path_to_data, class_name)
        if not os.path.isdir(folder_path):
            continue

        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)
            try:
                img = cv2.imread(file_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img_array = img_to_array(img) / 255.0
                feature_list.append(img_array)
                label_list.append(idx)
            except Exception:
                continue

    X = np.array(feature_list, dtype="float32")
    y = to_categorical(np.array(label_list))
    return X, y, class_names


# --------------------
# MODEL CREATION
# --------------------
def create_cnn_model(num_classes):
    """
    Builds a Convolutional Neural Network for image classification.
    """
    net = Sequential()
    net.add(Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)))
    net.add(MaxPooling2D(pool_size=(2, 2)))

    net.add(Conv2D(64, (3, 3), activation='relu'))
    net.add(MaxPooling2D(pool_size=(2, 2)))

    net.add(Flatten())
    net.add(Dense(128, activation='relu'))
    net.add(Dropout(0.4))
    net.add(Dense(num_classes, activation='softmax'))

    net.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return net


# --------------------
# TRAINING FUNCTION
# --------------------
def train_and_save(data_folder):
    """
    Trains a CNN on the dataset and saves the trained model.
    """
    X, y, labels = prepare_dataset(data_folder)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=1)

    model = create_cnn_model(len(labels))
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=8, batch_size=32)

    model.save(MODEL_FILE)
    print(f"Model saved as {MODEL_FILE}")
    return labels


# --------------------
# TESTING FUNCTION
# --------------------
def evaluate_model(data_folder):
    """
    Loads saved model and evaluates accuracy on given dataset.
    """
    if not os.path.exists(MODEL_FILE):
        print("No trained model found.")
        return
    X, y, _ = prepare_dataset(data_folder)
    model = load_model(MODEL_FILE)
    loss, acc = model.evaluate(X, y, verbose=0)
    print(f"Evaluation Accuracy: {acc*100:.2f}%")


# --------------------
# LIVE PREDICTION
# --------------------
def predict_live(class_labels):
    """
    Uses webcam feed to predict ASL signs in real-time.
    """
    if not os.path.exists(MODEL_FILE):
        print("No trained model found.")
        return

    model = load_model(MODEL_FILE)
    cam = cv2.VideoCapture(0)

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        roi = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        roi = img_to_array(roi) / 255.0
        roi = np.expand_dims(roi, axis=0)

        pred_idx = np.argmax(model.predict(roi))
        pred_label = class_labels[pred_idx]

        cv2.putText(frame, f"Prediction: {pred_label}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow("ASL Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


# --------------------
# MAIN MENU
# --------------------
if __name__ == "__main__":
    while True:
        print("\nASL Recognition System")
        print("1 - Train new model")
        print("2 - Evaluate existing model")
        print("3 - Predict via webcam")
        print("4 - Exit")

        choice = input("Enter choice: ").strip()

        if choice == "1":
            folder = input("Enter path to dataset: ").strip()
            if not os.path.exists(folder):
                print("Invalid dataset path.")
                continue
            labels = train_and_save(folder)

        elif choice == "2":
            folder = input("Enter path to evaluation dataset: ").strip()
            evaluate_model(folder)

        elif choice == "3":
            # You need to have labels stored or retrain before this
            dataset_path = input("Enter dataset path for label reference: ").strip()
            _, _, labels = prepare_dataset(dataset_path)
            predict_live(labels)

        elif choice == "4":
            print("Goodbye!")
            break

        else:
            print("Invalid choice, please try again.")
