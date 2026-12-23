import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, Callback

from preprocessing import load_data
from model import build_model
from evaluate import evaluate_model

EPOCHS = 15


class CleanMetricsCallback(Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        precision = logs.get('precision', 0)
        recall = logs.get('recall', 0)
        f1 = 2 * ((precision * recall) / (precision + recall + tf.keras.backend.epsilon()))

        print(
            f"\nEpoch {epoch+1}/{EPOCHS} -> "
            f"accuracy: {logs.get('accuracy'):.4f} - "
            f"loss: {logs.get('loss'):.4f} - "
            f"precision: {precision:.4f} - "
            f"recall: {recall:.4f} - "
            f"f1_score: {f1:.4f} - "
            f"val_accuracy: {logs.get('val_accuracy'):.4f} - "
            f"val_loss: {logs.get('val_loss'):.4f}"
        )


def main():
    train_generator, val_generator, test_generator = load_data()

    num_classes = train_generator.num_classes
    model = build_model(num_classes)

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=2,
            min_lr=1e-7
        ),
        ModelCheckpoint(
            "plant_disease_model.h5",
            monitor='val_accuracy',
            save_best_only=True
        ),
        CleanMetricsCallback()
    ]

    model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    evaluate_model(model, test_generator)
    model.save("plant_disease_model_final.h5")


if __name__ == "__main__":
    main()