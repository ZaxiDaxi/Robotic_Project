import os
import argparse
import datetime
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def build_model(img_size, num_classes, dropout=0.2):
    inputs = layers.Input(shape=(img_size, img_size, 3))

    # small augmentation
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.1)(x)

    x = layers.Lambda(preprocess_input, name="preprocess")(x)

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs)


def plot_and_save(history, out_dir, show=True):
    os.makedirs(out_dir, exist_ok=True)
    h = history.history

    acc_key = "accuracy" if "accuracy" in h else ("acc" if "acc" in h else None)
    val_acc_key = "val_accuracy" if "val_accuracy" in h else ("val_acc" if "val_acc" in h else None)

    # Loss curve
    plt.figure()
    plt.plot(h["loss"], label="train loss")
    plt.plot(h["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss curve")
    plt.legend()
    loss_path = os.path.join(out_dir, "loss_curve.png")
    plt.savefig(loss_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # Accuracy curve
    acc_path = None
    if acc_key and val_acc_key:
        plt.figure()
        plt.plot(h[acc_key], label="train acc")
        plt.plot(h[val_acc_key], label="val acc")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy curve")
        plt.legend()
        acc_path = os.path.join(out_dir, "accuracy_curve.png")
        plt.savefig(acc_path, dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()

    return loss_path, acc_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="ahTeng")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--no_show", action="store_true")
    args = parser.parse_args()

    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")
    test_dir = os.path.join(args.data_dir, "test")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"Expected folders:\n- {train_dir}\n- {val_dir}\n"
            f"(and optional {test_dir})"
        )

    tf.keras.utils.set_random_seed(42)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="int",
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    model = build_model(args.img_size, num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    # (1) MODEL SUMMARY screenshot
    print("\n================ MODEL SUMMARY ================\n")
    model.summary()
    print("\n================================================\n")

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join("outputs", f"run-{run_id}")
    os.makedirs(out_dir, exist_ok=True)

    log_dir = os.path.join("logs", "fit", run_id)

    early_cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        restore_best_weights=True,
        verbose=1,
    )

    callbacks = [
        tf.keras.callbacks.TensorBoard(log_dir=log_dir),
        tf.keras.callbacks.CSVLogger(os.path.join(out_dir, "training_log.csv")),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(out_dir, "best_model.h5"),  # <--- matches PDF (.h5)
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        early_cb,
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # (4) EarlyStopping + best epoch (optional screenshot)
    val_losses = history.history.get("val_loss", [])
    best_epoch = int(np.argmin(val_losses) + 1) if len(val_losses) else None

    if early_cb.stopped_epoch > 0:
        stopped_epoch = int(early_cb.stopped_epoch + 1)
        print(f"\nEarlyStopping TRIGGERED at epoch: {stopped_epoch}")
    else:
        print("\nEarlyStopping did NOT trigger (trained full epochs).")

    if best_epoch is not None:
        print(f"Best epoch (lowest val_loss): {best_epoch} | best val_loss: {min(val_losses):.6f}")

    # (2) + (3) curves (saved + show)
    loss_path, acc_path = plot_and_save(history, out_dir, show=(not args.no_show))

    print("\nSaved outputs:")
    print(f"- Best model: {os.path.join(out_dir, 'best_model.h5')}")
    print(f"- Training log CSV: {os.path.join(out_dir, 'training_log.csv')}")
    print(f"- Loss curve: {loss_path}")
    if acc_path:
        print(f"- Accuracy curve: {acc_path}")
    print(f"- TensorBoard logdir: {log_dir}")

    # optional test evaluation
    if os.path.isdir(test_dir):
        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            label_mode="int",
            shuffle=False,
        ).cache().prefetch(AUTOTUNE)

        test_loss, test_acc = model.evaluate(test_ds, verbose=1)
        print(f"\nTest -> loss: {test_loss:.4f}, acc: {test_acc:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
