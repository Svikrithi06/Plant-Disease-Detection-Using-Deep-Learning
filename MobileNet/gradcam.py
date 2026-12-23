import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet import preprocess_input

IMG_SIZE = 224


def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap.numpy()
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    return heatmap


def display_gradcam(
    img_path,
    model_path="plant_disease_model.h5",
    last_conv_layer_name="conv_pw_13_relu"
):
    model = load_model(model_path)

    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    original_img = img_array.astype("uint8")

    input_array = np.expand_dims(img_array, axis=0)
    input_array = preprocess_input(input_array)

    heatmap = make_gradcam_heatmap(input_array, model, last_conv_layer_name)

    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)

    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(original_img, 0.55, heatmap_color, 0.45, 0)

    plt.figure(figsize=(4, 4))
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title("MobileNet Grad-CAM")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    sample_image_path = r"C:\Users\katep\Downloads\plant pathology dataset\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\train\Tomato___Late_blight\ef80fa2f-c46a-429d-a78a-b873bf6b27f9___RS_Late.B 6458.JPG"
    display_gradcam(sample_image_path)