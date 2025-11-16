import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import warnings
warnings.filterwarnings("ignore")


class WildlifeImageTrainer:
    def __init__(self, root_dir, image_shape=(224, 224), batch_sz=32):
        """
        Setup the trainer with dataset path and training parameters.
        """
        self.root_dir = root_dir
        self.image_shape = image_shape
        self.batch_sz = batch_sz
        self.class_labels = []
        self.model = None
        self.history = None

    # ---------------- DATA PREP ----------------
    def inspect_dataset(self):
        """
        Print dataset stats and show class distribution.
        """
        folders = [f for f in os.listdir(self.root_dir)
                   if os.path.isdir(os.path.join(self.root_dir, f))]
        folders.sort()
        self.class_labels = folders

        counts = {}
        for cls in folders:
            cls_path = os.path.join(self.root_dir, cls)
            imgs = [img for img in os.listdir(cls_path)
                    if img.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tiff'))]
            counts[cls] = len(imgs)

        total = sum(counts.values())
        print(f"Classes: {folders}")
        print(f"Total images: {total}")
        print("Per-class counts:", counts)

        # Plot
        plt.figure(figsize=(10, 5))
        sns.barplot(x=list(counts.keys()), y=list(counts.values()))
        plt.xticks(rotation=45)
        plt.title("Class Distribution")
        plt.tight_layout()
        plt.show()

        return counts

    def build_tf_dataset(self, train_fraction=0.65):
        """
        Create TensorFlow datasets for train and validation sets.
        """
        ds_train = tf.keras.utils.image_dataset_from_directory(
            self.root_dir,
            validation_split=1-train_fraction,
            subset="training",
            seed=42,
            image_size=self.image_shape,
            batch_size=self.batch_sz
        )

        ds_val = tf.keras.utils.image_dataset_from_directory(
            self.root_dir,
            validation_split=1-train_fraction,
            subset="validation",
            seed=42,
            image_size=self.image_shape,
            batch_size=self.batch_sz
        )

        # Normalize
        normalization = layers.Rescaling(1./255)
        self.train_data = ds_train.map(lambda x, y: (normalization(x), y))
        self.val_data = ds_val.map(lambda x, y: (normalization(x), y))

        self.class_labels = ds_train.class_names
        print("Classes:", self.class_labels)
        print(f"Training batches: {len(ds_train)}, Validation batches: {len(ds_val)}")

    def preview_images(self, samples=9):
        """
        Show some training images.
        """
        plt.figure(figsize=(8, 8))
        for images, labels in self.train_data.take(1):
            for i in range(samples):
                ax = plt.subplot(3, 3, i + 1)
                plt.imshow(images[i].numpy())
                plt.title(self.class_labels[labels[i]])
                plt.axis("off")
        plt.show()

    # ---------------- MODEL SETUP ----------------
    def init_model(self, architecture="simple"):
        """
        Create model based on chosen architecture.
        """
        num_cls = len(self.class_labels)

        if architecture == "simple":
            net = models.Sequential([
                layers.Conv2D(32, (3, 3), activation="relu", input_shape=(*self.image_shape, 3)),
                layers.MaxPooling2D(2, 2),
                layers.Conv2D(64, (3, 3), activation="relu"),
                layers.MaxPooling2D(2, 2),
                layers.Flatten(),
                layers.Dense(128, activation="relu"),
                layers.Dropout(0.3),
                layers.Dense(num_cls, activation="softmax")
            ])

        elif architecture == "vgg16":
            base = VGG16(weights="imagenet", include_top=False,
                         input_shape=(*self.image_shape, 3))
            base.trainable = False
            net = models.Sequential([
                base,
                layers.GlobalAveragePooling2D(),
                layers.Dense(256, activation="relu"),
                layers.Dropout(0.4),
                layers.Dense(num_cls, activation="softmax")
            ])

        elif architecture == "resnet50":
            base = ResNet50(weights="imagenet", include_top=False,
                            input_shape=(*self.image_shape, 3))
            base.trainable = False
            net = models.Sequential([
                base,
                layers.GlobalAveragePooling2D(),
                layers.Dense(256, activation="relu"),
                layers.Dropout(0.4),
                layers.Dense(num_cls, activation="softmax")
            ])
        else:
            raise ValueError("Unknown architecture")

        net.compile(optimizer=Adam(1e-3),
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"])
        self.model = net
        print(net.summary())

    # ---------------- TRAINING ----------------
    def fit(self, max_epochs=50, patience=8):
        """
        Train the model with early stopping.
        """
        stop_early = EarlyStopping(monitor="val_accuracy",
                                   patience=patience,
                                   restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor="val_loss",
                                      patience=4,
                                      factor=0.3,
                                      verbose=1)

        self.history = self.model.fit(
            self.train_data,
            validation_data=self.val_data,
            epochs=max_epochs,
            callbacks=[stop_early, reduce_lr],
            verbose=1
        )

    def plot_progress(self):
        """
        Plot learning curves.
        """
        if not self.history:
            print("Train the model first.")
            return

        hist = self.history.history
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(hist["accuracy"], label="train")
        plt.plot(hist["val_accuracy"], label="val")
        plt.title("Accuracy")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(hist["loss"], label="train")
        plt.plot(hist["val_loss"], label="val")
        plt.title("Loss")
        plt.legend()

        plt.show()
    def classify_single_image(self, img_path):
        """
        Classify a single image file into one of the trained classes.
        """
        img = tf.keras.utils.load_img(img_path, target_size=self.image_shape)
        img_array = tf.keras.utils.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)  # shape (1, h, w, 3)

        preds = self.model.predict(img_array, verbose=0)
        predicted_class = self.class_labels[np.argmax(preds)]
        confidence = np.max(preds) * 100

        print(f"Predicted: {predicted_class} ({confidence:.2f}% confidence)")

    # ---------------- EVALUATION ----------------
    def assess(self):
        """
        Evaluate model on validation set with confusion matrix.
        """
        y_true = []
        y_pred = []

        for images, labels in self.val_data:
            preds = self.model.predict(images, verbose=0)
            y_true.extend(labels.numpy())
            y_pred.extend(np.argmax(preds, axis=1))

        acc = accuracy_score(y_true, y_pred)
        print(f"Validation Accuracy: {acc*100:.2f}%")
        print("\n", classification_report(y_true, y_pred, target_names=self.class_labels))

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d",
                    xticklabels=self.class_labels,
                    yticklabels=self.class_labels)
        plt.title("Confusion Matrix")
        plt.show()


if __name__ == "__main__":
    DATASET_DIR = "C:\\Users\\PC\\OneDrive\\Desktop\\Projects\\animal_classification\\Animal Classification\\animals dataset"

    trainer = WildlifeImageTrainer(DATASET_DIR)
    trainer.inspect_dataset()
    trainer.build_tf_dataset(train_fraction=0.65)
    trainer.preview_images()
    trainer.init_model(architecture="vgg16")

    # Train the model
    history = trainer.fit(max_epochs=30, patience=5)
    trainer.plot_progress()

    # Evaluate model and print accuracy
    loss, acc = trainer.assess()
    print(f"\nModel Accuracy: {acc * 100:.2f}%")
    if acc < 0.80:
        print("Accuracy is below 80%. Consider adjusting the dataset or training parameters.")

    # ----------- IMAGE PREDICTION FROM INPUT -----------
    while True:
        img_path = input("\nEnter the path to an image for classification (or 'q' to quit): ").strip()
        if img_path.lower() == "q":
            break
        if os.path.isfile(img_path):
            trainer.classify_single_image(img_path)
        else:
            print("Invalid image path. Try again.")

