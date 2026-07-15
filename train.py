"""Scripts d'entraînement — U-Net Mobile + EfficientNet-B2."""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2, EfficientNetB2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from config import INPUT_SIZE_SEGMENTATION, INPUT_SIZE_CLASSIFICATION, CLASSES, MODELS_DIR


# ============================================================
# U-NET MOBILE (MobileNetV2 encoder + décodeur léger)
# ============================================================
def build_unet_mobile(input_shape=(256, 256, 3), num_classes=1):
    """Construit U-Net avec encodeur MobileNetV2."""
    encoder = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    # Skip connections depuis les blocs MobileNetV2
    skip_names = ["block_1_expand_relu", "block_3_expand_relu",
                  "block_6_expand_relu", "block_13_expand_relu"]
    skips = [encoder.get_layer(name).output for name in skip_names]
    bridge = encoder.output

    # Décodeur à 4 niveaux
    x = bridge
    decoder_filters = [256, 128, 64, 32]
    for i, filters in enumerate(decoder_filters):
        x = layers.UpSampling2D(2)(x)
        if i < len(skips):
            skip = skips[-(i+1)]
            # Ajuster les dimensions si nécessaire
            if x.shape[1] != skip.shape[1] or x.shape[2] != skip.shape[2]:
                x = layers.Resizing(skip.shape[1], skip.shape[2])(x)
            x = layers.Concatenate()([x, skip])
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)

    # Upsampling final pour atteindre la taille d'entrée
    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    output = layers.Conv2D(num_classes, 1, activation="sigmoid")(x)

    model = Model(inputs=encoder.input, outputs=output, name="UNet_Mobile")
    return model


def dice_loss(y_true, y_pred, smooth=1.0):
    """Dice loss pour segmentation."""
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)


def combined_loss(y_true, y_pred):
    """Dice + Binary Cross-Entropy."""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return dice_loss(y_true, y_pred) + tf.reduce_mean(bce)


def train_unet(train_dataset, val_dataset, epochs=100, batch_size=8):
    """Entraîne le U-Net Mobile."""
    model = build_unet_mobile()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=combined_loss,
                  metrics=["accuracy", dice_coefficient_metric])

    callbacks = [
        ModelCheckpoint(os.path.join(MODELS_DIR, "unet_mobile_best.keras"),
                       monitor="val_loss", save_best_only=True),
        EarlyStopping(patience=15, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-7),
    ]
    history = model.fit(train_dataset, validation_data=val_dataset,
                       epochs=epochs, batch_size=batch_size, callbacks=callbacks)
    # Export TFLite
    _export_tflite(model, os.path.join(MODELS_DIR, "unet_mobile_fp32.tflite"))
    return model, history


def dice_coefficient_metric(y_true, y_pred):
    smooth = 1.0
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)


# ============================================================
# EFFICIENTNET-B2 (Classification multi-modalité)
# ============================================================
def build_efficientnet_classifier(modality, dropout_rate=0.3):
    """EfficientNet-B2 avec MC Dropout et tête spécialisée."""
    num_classes = len(CLASSES[modality])
    base = EfficientNetB2(include_top=False, weights="imagenet",
                          input_shape=(*INPUT_SIZE_CLASSIFICATION, 3))
    # Geler les premières couches
    for layer in base.layers[:200]:
        layer.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x, training=True)  # MC Dropout : toujours actif
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x, training=True)
    output = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=output, name=f"EfficientNet_B2_{modality}")
    return model


def train_efficientnet(modality, train_dataset, val_dataset, epochs=50, batch_size=16):
    """Entraîne EfficientNet-B2 pour une modalité."""
    model = build_efficientnet_classifier(modality)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="categorical_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

    callbacks = [
        ModelCheckpoint(os.path.join(MODELS_DIR, f"efficientnet_b2_{modality}_best.keras"),
                       monitor="val_auc", mode="max", save_best_only=True),
        EarlyStopping(patience=10, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7),
    ]
    history = model.fit(train_dataset, validation_data=val_dataset,
                       epochs=epochs, batch_size=batch_size, callbacks=callbacks)
    _export_tflite(model, os.path.join(MODELS_DIR, f"efficientnet_b2_{modality}.tflite"))
    return model, history


# ============================================================
# RANDOM FOREST RADIOMIQUE
# ============================================================
def train_radiomics_rf(modality, features_matrix, labels):
    """Entraîne le Random Forest pour la prédiction de grade."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    import joblib

    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    scores = cross_val_score(rf, features_matrix, labels, cv=5, scoring="roc_auc_ovr")
    print(f"RF {modality} — AUC CV: {scores.mean():.4f} ± {scores.std():.4f}")

    rf.fit(features_matrix, labels)
    model_path = os.path.join(MODELS_DIR, f"radiomics_rf_{modality}.joblib")
    joblib.dump(rf, model_path)
    return rf, scores


# ============================================================
# UTILITAIRES
# ============================================================
def _export_tflite(model, output_path):
    """Exporte un modèle Keras en TFLite FP32."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)


def create_data_generator(data_dir, modality, target="classification", batch_size=16):
    """Crée un générateur de données depuis un dossier structuré."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    size = INPUT_SIZE_CLASSIFICATION if target == "classification" else INPUT_SIZE_SEGMENTATION
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                                rotation_range=15, horizontal_flip=True,
                                width_shift_range=0.1, height_shift_range=0.1)
    generator = datagen.flow_from_directory(data_dir, target_size=size,
                                           batch_size=batch_size, class_mode="categorical",
                                           subset="training")
    return generator


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Entraînement MedCam-Pi")
    parser.add_argument("--model", choices=["unet", "efficientnet", "rf"], required=True)
    parser.add_argument("--modality", choices=list(CLASSES.keys()), default="brain_mri")
    parser.add_argument("--data_dir", required=True, help="Dossier des données")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    if args.model == "unet":
        print("Entraînement U-Net Mobile...")
        train_gen = create_data_generator(args.data_dir, args.modality, "segmentation", args.batch_size)
        val_gen = create_data_generator(args.data_dir, args.modality, "segmentation", args.batch_size)
        train_unet(train_gen, val_gen, args.epochs, args.batch_size)
    elif args.model == "efficientnet":
        print(f"Entraînement EfficientNet-B2 [{args.modality}]...")
        train_gen = create_data_generator(args.data_dir, args.modality, "classification", args.batch_size)
        val_gen = create_data_generator(args.data_dir, args.modality, "classification", args.batch_size)
        train_efficientnet(args.modality, train_gen, val_gen, args.epochs, args.batch_size)
    elif args.model == "rf":
        print(f"Entraînement Random Forest [{args.modality}]...")
        print("Note: Nécessite features_matrix.npy et labels.npy dans data_dir")
        features = np.load(os.path.join(args.data_dir, "features_matrix.npy"))
        labels = np.load(os.path.join(args.data_dir, "labels.npy"))
        train_radiomics_rf(args.modality, features, labels)
