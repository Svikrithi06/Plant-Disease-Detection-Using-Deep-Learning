# 🌱 Plant Disease Detection Using Deep Learning

## 📌 Project Overview

Plant diseases can significantly affect agricultural productivity and crop quality. Early identification of plant diseases helps farmers take appropriate preventive and corrective measures.

This project implements a **Deep Learning-based Plant Disease Detection System** using two Convolutional Neural Network (CNN) architectures: **EfficientNetB3 and MobileNet**.

Both models use transfer learning with pretrained ImageNet weights to classify plant leaf images into 38 different plant disease and healthy categories.

The project also incorporates model evaluation techniques and Grad-CAM visualizations to understand and interpret the predictions.

## 🎯 Project Objectives

- Develop an automated plant disease classification system using deep learning.
- Implement and evaluate EfficientNetB3 and MobileNet architectures.
- Apply transfer learning to improve classification performance.
- Use data augmentation techniques to improve model generalization.
- Evaluate model performance using accuracy, precision, recall, F1-score and confusion matrices.
- Apply Grad-CAM to visualize the image regions influencing model predictions.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Architectures | EfficientNetB3, MobileNet |
| Image Processing | OpenCV, Pillow |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Evaluation | Scikit-learn |
| Development Environment | VS Code |

## 📂 Dataset

**Dataset:** New Plant Diseases Dataset

- Contains 38 plant disease and healthy categories.
- Includes images from multiple plant species.
- Used for training, validation and evaluation.
- Images are resized and preprocessed according to the selected model architecture.

**Dataset Link:** [New Plant Diseases Dataset – Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)

*Note: The dataset is not included in this repository because of its large size.*

## 🧠 Model Architectures

### 1. EfficientNetB3

EfficientNetB3 is a convolutional neural network architecture that balances model accuracy and computational efficiency.

**Implementation Details:**
- Pretrained ImageNet weights.
- Input image size: 300 × 300 pixels.
- Transfer learning with partial fine-tuning.
- Last 30 layers made trainable.
- Global Average Pooling layer.
- Fully connected Dense layer with 512 neurons.
- Dropout rate: 0.5.
- Softmax activation for 38-class classification.

**Data Augmentation:**
- Rotation
- Zoom
- Horizontal flipping

**Implementation Files:**
- `model.py` – Builds the EfficientNetB3 architecture.
- `preprocessing.py` – Loads and preprocesses the dataset.
- `train.py` – Trains the model.
- `evaluate.py` – Evaluates model performance.
- `gradcam.py` – Generates Grad-CAM visualizations.
- `predict.py` – Predicts plant diseases from new images.

### 2. MobileNet

MobileNet is a lightweight CNN architecture designed for efficient image classification and applications with limited computational resources.

**Implementation Details:**
- Pretrained ImageNet weights.
- Input image size: 224 × 224 pixels.
- Transfer learning with partial fine-tuning.
- Last 30 layers made trainable.
- Global Average Pooling layer.
- Fully connected Dense layer with 256 neurons.
- Dropout rate: 0.5.
- Softmax activation for 38-class classification.

**Data Augmentation:**
- Rotation
- Zoom
- Horizontal flipping

**Implementation Files:**
- `model.py` – Builds the MobileNet architecture.
- `preprocessing.py` – Loads and preprocesses the dataset.
- `train.py` – Trains the model.
- `evaluate.py` – Evaluates model performance.
- `gradcam.py` – Generates Grad-CAM visualizations.
- `predict.py` – Predicts plant diseases from new images.

## ⚙️ Methodology

The project follows these major stages:

1. **Data Collection:** Obtain the New Plant Diseases Dataset.
2. **Data Preprocessing:** Resize images and apply model-specific preprocessing.
3. **Data Augmentation:** Apply rotation, zoom and horizontal flipping to training images.
4. **Model Building:** Implement EfficientNetB3 and MobileNet using transfer learning.
5. **Model Training:** Train the models using the Adam optimizer and categorical cross-entropy loss.
6. **Model Evaluation:** Calculate accuracy, precision, recall and F1-score.
7. **Visualization:** Generate confusion matrices and Grad-CAM heatmaps.
8. **Prediction:** Classify new plant leaf images and display the predicted disease and confidence.

## 📊 Model Evaluation

Both architectures are evaluated using the following performance metrics:

| Metric | Description |
|---|---|
| Accuracy | Measures the proportion of correctly classified images. |
| Precision | Measures how many predicted positive classifications are correct. |
| Recall | Measures how many actual positive instances are identified. |
| F1-score | Represents the balance between precision and recall. |
| Confusion Matrix | Shows correct classifications and misclassifications across classes. |

## 🔍 Grad-CAM Visualization

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to interpret the predictions made by the deep learning models.

It generates heatmaps highlighting the regions of a leaf image that influence the model's classification.

- **Red:** Higher importance.
- **Yellow and Green:** Moderate importance.
- **Blue:** Lower importance.

This helps understand whether the models focus on relevant disease-affected regions of the leaf.

## 📁 Project Structure

```text
Plant-Disease-Detection-Using-Deep-Learning/
│
├── EfficientNet_B3/
│   ├── train.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── predict.py
│
├── MobileNet/
│   ├── train.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── predict.py
│
├── Results/
│   ├── EfficientNetB3/
│   │   ├── Confusion_Matrix/
│   │   ├── GradCAM_Heatmaps/
│   │   └── Model_Results/
│   │
│   └── MobileNet/
│       ├── Confusion_Matrix/
│       ├── GradCAM_Heatmaps/
│       └── Model_Results/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Plant-Disease-Detection-Using-Deep-Learning.git

cd Plant-Disease-Detection-Using-Deep-Learning
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the New Plant Diseases Dataset from Kaggle and extract it locally.

Update the `TRAIN_DIR`, `VALID_DIR` and `TEST_DIR` paths in the respective `preprocessing.py` files.

### 5. Run EfficientNetB3

```bash
cd EfficientNet_B3

python train.py
python evaluate.py
python gradcam.py
python predict.py
```

### 6. Run MobileNet

Open another terminal from the main project folder:

```bash
cd MobileNet

python train.py
python evaluate.py
python gradcam.py
python predict.py
```

*Note: Training generates the trained model files required for evaluation and prediction. Update the sample image paths in prediction and Grad-CAM scripts to point to images available on your computer.*

## 📈 Results and Visualizations

The `Results` folder contains the outputs generated by both architectures.

These include:

- Confusion Matrix visualizations.
- Grad-CAM heatmaps.
- Model evaluation results containing accuracy, precision, recall and F1-score.

Refer to the respective model folders to explore their outputs.

## 🔮 Future Enhancements

- Develop a web-based application for real-time plant disease detection.
- Deploy the trained models using Flask or FastAPI.
- Explore mobile deployment using TensorFlow Lite.
- Compare model accuracy, inference time and model size.
- Extend the system with more plant species and disease categories.

## 👩‍💻 Author

**Katepalli Svikrithi**

B.Tech – Computer Science and Engineering (AIML & IoT)

VNR Vignana Jyothi Institute of Engineering and Technology, Hyderabad

---
