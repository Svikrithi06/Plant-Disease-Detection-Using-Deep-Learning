import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from preprocessing import load_data
from model import build_model
from evaluate import evaluate_model

EPOCHS = 15


def main():
    train_generator, val_generator, test_generator = load_data()

    print("Train classes:", train_generator.class_indices)
    print("Validation classes:", val_generator.class_indices)

    num_classes = train_generator.num_classes
    model = build_model(num_classes)

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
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
        )
    ]

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    evaluate_model(model, test_generator)

    # Save final model too
    model.save("plant_disease_model_final.h5")


if __name__ == "__main__":
    main()