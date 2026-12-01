import argparse
import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")
SAVE_DIR = os.path.join(BASE_DIR, "saved_models")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


def load_test_dataset(test_dir):
    """Load and prefetch the local test dataset without shuffling."""
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )
    class_names = test_ds.class_names
    return test_ds.prefetch(buffer_size=tf.data.AUTOTUNE), class_names


def load_datasets(train_dir, test_dir):
    """Load local train and test datasets and compute balanced class weights."""
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    test_ds, test_classes = load_test_dataset(test_dir)

    class_names = train_ds.class_names
    if test_classes != class_names:
        raise ValueError(
            f"Train classes {class_names} do not match test classes {test_classes}"
        )

    num_classes = len(class_names)
    print("Classes:", class_names, flush=True)

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    y_train_indices = np.array(
        [
            class_to_idx[os.path.basename(os.path.dirname(path))]
            for path in train_ds.file_paths
        ]
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=y_train_indices,
    )
    class_weight_dict = dict(enumerate(weights))
    print("Class Weights:", class_weight_dict, flush=True)

    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return train_ds, test_ds, class_names, class_weight_dict


def train_single_model(
    model_name,
    base_cls,
    preprocess_fn,
    train_ds,
    test_ds,
    class_names,
    class_weight_dict,
    save_dir,
    head_epochs=6,
    finetune_epochs=18,
    limit_batches=None,
):
    """Train a transfer-learning model in two stages and evaluate with TTA."""
    print(f"\n================ {model_name} ================")
    tf.keras.backend.clear_session()
    num_classes = len(class_names)

    train_data = train_ds.take(limit_batches) if limit_batches else train_ds
    test_data = test_ds.take(limit_batches) if limit_batches else test_ds

    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = preprocess_fn(x)

    base_model = base_cls(include_top=False, weights="imagenet", input_tensor=x)
    base_model.trainable = False

    out = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    out = tf.keras.layers.BatchNormalization()(out)
    out = tf.keras.layers.Dropout(0.35)(out)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(out)

    model = tf.keras.Model(inputs, outputs)

    # Stage 1: Head Training
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    model.fit(
        train_data,
        validation_data=test_data,
        epochs=head_epochs,
        class_weight=class_weight_dict,
        verbose=1,
    )

    # Stage 2: Fine-Tuning Top 40 Layers (BatchNorm Frozen)
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", factor=0.3, patience=2, min_lr=1e-6
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
    ]

    model.fit(
        train_data,
        validation_data=test_data,
        epochs=finetune_epochs,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # Save best model locally
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f"{model_name}_best.keras")
    model.save(model_path)
    print(f"Saved model to: {model_path}")

    # Test-Time Augmentation (Original + Horizontal Flip Average)
    acc = evaluate_model_tta(model_name, model, test_data, class_names)
    return model, acc


def evaluate_model_tta(model_name, model, test_data, class_names):
    """Evaluate a trained model on test_data using horizontal-flip TTA."""
    num_classes = len(class_names)
    y_true, y_pred = [], []
    for imgs, labels in test_data:
        preds_orig = model.predict(imgs, verbose=0)
        preds_flip = model.predict(tf.image.flip_left_right(imgs), verbose=0)
        preds_avg = (preds_orig + preds_flip) / 2.0
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds_avg, axis=1))

    acc = np.mean(np.array(y_true) == np.array(y_pred)) * 100
    print(f"\n>>> {model_name} Final TTA Test Accuracy: {acc:.2f}%", flush=True)
    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(num_classes),
            target_names=class_names,
            digits=3,
            zero_division=0,
        ),
        flush=True,
    )
    return acc


def evaluate_saved_models(model_names, test_ds, class_names, save_dir, limit_batches=None):
    """Load already-saved .keras models and evaluate their TTA test accuracy."""
    test_data = test_ds.take(limit_batches) if limit_batches else test_ds
    results = {}
    for model_name in model_names:
        model_path = os.path.join(save_dir, f"{model_name}_best.keras")
        if not os.path.isfile(model_path):
            print(f"Skipping {model_name}: {model_path} not found.", flush=True)
            continue
        print(f"\n================ {model_name} (Saved) ================", flush=True)
        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(model_path, compile=False)
        results[model_name] = evaluate_model_tta(model_name, model, test_data, class_names)
    return results


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    model_registry = {
        "MobileNetV2": (
            tf.keras.applications.MobileNetV2,
            tf.keras.applications.mobilenet_v2.preprocess_input,
        ),
        "EfficientNetB0": (
            tf.keras.applications.EfficientNetB0,
            tf.keras.applications.efficientnet.preprocess_input,
        ),
        "ResNet50": (
            tf.keras.applications.ResNet50,
            tf.keras.applications.resnet50.preprocess_input,
        ),
        "DenseNet121": (
            tf.keras.applications.DenseNet121,
            tf.keras.applications.densenet.preprocess_input,
        ),
        "ConvNeXtTiny": (
            tf.keras.applications.ConvNeXtTiny,
            tf.keras.applications.convnext.preprocess_input,
        ),
    }
    model_names = list(model_registry.keys())

    parser = argparse.ArgumentParser(
        description="Evaluate saved brinjal models or train models using local train/test folders."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=model_names,
        help="Model backbones to evaluate or train (defaults to all saved models in eval mode, or all registered models in train mode).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate already-saved models in saved_models without retraining (default when saved models exist).",
    )
    mode_group.add_argument(
        "--train",
        action="store_true",
        help="Train (or retrain) the selected models from scratch and overwrite saved_models.",
    )
    parser.add_argument(
        "--head-epochs",
        type=int,
        default=6,
        help="Number of head-training epochs (Stage 1).",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=18,
        help="Number of fine-tuning epochs (Stage 2).",
    )
    parser.add_argument(
        "--limit-batches",
        type=int,
        default=None,
        help="Optional batch limit per epoch/evaluation for quick verification runs.",
    )
    args = parser.parse_args()

    has_saved = os.path.isdir(SAVE_DIR) and any(
        f.endswith(".keras") for f in os.listdir(SAVE_DIR)
    )
    eval_only = args.eval_only or (not args.train and has_saved)

    if eval_only:
        target_models = args.models or [
            name
            for name in model_names
            if os.path.isfile(os.path.join(SAVE_DIR, f"{name}_best.keras"))
        ]
        print(f"Using test dir:  {TEST_DIR}")
        print(f"Loading saved models from: {SAVE_DIR}")
        test_ds, class_names = load_test_dataset(TEST_DIR)
        print("Classes:", class_names, flush=True)
        results = evaluate_saved_models(
            target_models,
            test_ds,
            class_names,
            SAVE_DIR,
            limit_batches=args.limit_batches,
        )
    else:
        target_models = args.models or model_names
        print(f"Using train dir: {TRAIN_DIR}")
        print(f"Using test dir:  {TEST_DIR}")
        print(f"Saving models to: {SAVE_DIR}")

        train_ds, test_ds, class_names, class_weight_dict = load_datasets(
            TRAIN_DIR, TEST_DIR
        )

        results = {}
        for model_name in target_models:
            base_cls, preprocess_fn = model_registry[model_name]
            _, acc = train_single_model(
                model_name=model_name,
                base_cls=base_cls,
                preprocess_fn=preprocess_fn,
                train_ds=train_ds,
                test_ds=test_ds,
                class_names=class_names,
                class_weight_dict=class_weight_dict,
                save_dir=SAVE_DIR,
                head_epochs=args.head_epochs,
                finetune_epochs=args.finetune_epochs,
                limit_batches=args.limit_batches,
            )
            results[model_name] = acc

    print("\n================ Summary ================")
    for model_name, acc in results.items():
        print(f"{model_name}: {acc:.2f}% TTA Test Accuracy")


if __name__ == "__main__":
    main()
