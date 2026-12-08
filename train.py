"""
Train a plant-leaf disease classifier using transfer learning (MobileNetV2).

Expected dataset structure:
dataset/
  train/
    Apple___healthy/
    Apple___Black_rot/
    ...
  validation/
    Apple___healthy/
    Apple___Black_rot/
    ...

Each class folder should contain leaf images. The class-folder names become labels.
"""
from pathlib import Path
import json
import tensorflow as tf
from tensorflow.keras import layers

DATA_DIR = Path(r"C:\Users\samri\Downloads\PlantVillage_Extracted\archive\plantvillage dataset\color")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (160,160)
BATCH_SIZE = 8
EPOCHS = 3
SEED = 42

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="categorical"
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
   seed=SEED, label_mode="categorical"
)

class_names = train_ds.class_names

with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(200).prefetch(1)
val_ds = val_ds.cache().prefetch(1)

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
], name="data_augmentation")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
)
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR/"plant_disease_model.keras"),
        save_best_only=True, monitor="val_accuracy"
    )
]

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
loss, accuracy = model.evaluate(val_ds, verbose=0)
print(f"Validation accuracy: {accuracy:.2%}")
print("Saved model to model/plant_disease_model.keras")