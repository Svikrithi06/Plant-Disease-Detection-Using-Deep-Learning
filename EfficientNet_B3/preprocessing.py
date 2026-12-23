import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = 300
BATCH_SIZE = 32

TRAIN_DIR = r"C:\Users\katep\Downloads\plant pathology dataset\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\train"
VALID_DIR = r"C:\Users\katep\Downloads\plant pathology dataset\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid"
TEST_DIR = r"C:\Users\katep\Downloads\plant pathology dataset\test\test"


def has_class_subfolders(directory):
    if not os.path.exists(directory):
        return False
    return any(
        os.path.isdir(os.path.join(directory, entry))
        for entry in os.listdir(directory)
    )


def load_data():
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )

    valid_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = valid_datagen.flow_from_directory(
        VALID_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    # If real test folder is not structured into class subfolders, reuse validation set as test set
    if has_class_subfolders(TEST_DIR):
        test_generator = valid_datagen.flow_from_directory(
            TEST_DIR,
            target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
    else:
        print("Test folder has no class subfolders. Using validation generator as test generator.")
        test_generator = val_generator

    return train_generator, val_generator, test_generator