# Dataset Information

## Dataset Used

This project uses the **CUB-200 Bird Species XML Detection Dataset** from Kaggle.

Dataset source:

```text
https://www.kaggle.com/datasets/sovitrath/cub-200-bird-species-xml-detection-dataset
```

Kaggle dataset slug:

```text
sovitrath/cub-200-bird-species-xml-detection-dataset
```

This dataset was used as the starting point for training the custom bird detection model used in this Coral Dev Board Micro project.

---

## Why This Dataset Was Used

The goal of this project was to train a custom object detection model that can detect birds on the Coral Dev Board Micro.

This dataset was suitable because it already provides bird images with object detection annotations in XML format. This made it easier to prepare the data for an SSD MobileNet object detection training pipeline.

---

## Dataset Format

The dataset contains bird images and corresponding XML annotation files.

The annotations follow a Pascal VOC-style XML format. Each XML file describes the object location in the image using bounding box coordinates.

A typical annotation contains information such as:

```text
filename
image width
image height
object name / class label
bounding box coordinates:
  xmin
  ymin
  xmax
  ymax
```

The training pipeline expects the dataset to be arranged in a structure similar to:

```text
cub_200_2011_xml/
  train_images/
  train_labels/
  valid_images/
  valid_labels/
```

Where:

```text
train_images/   contains training images
train_labels/   contains XML labels for training images
valid_images/   contains validation images
valid_labels/   contains XML labels for validation images
```

---

## How We Used the Dataset in This Project

For this project, the dataset was first downloaded from Kaggle.

After downloading, we uploaded the dataset to Google Drive and mounted Google Drive inside the Colab notebook. The Colab training script then accessed the dataset from the Google Drive path.

This was the workflow used during training:

```text
1. Download dataset from Kaggle
2. Upload extracted dataset to Google Drive
3. Mount Google Drive in Colab
4. Point the training notebook to the dataset folder in Drive
5. Prepare records and train the object detection model
```

Other users do not have to follow the exact same method. They can edit the notebook and load the dataset in any way they prefer, such as:

```text
direct Kaggle download inside Colab
manual upload to Colab
Google Drive mounting
local training environment
cloud VM storage
```

The important thing is that the final dataset path in the notebook points to the correct folder containing the image and XML annotation directories.

---

## One-Class Training Setup

Although the original dataset contains multiple bird species, this project treats all species as one object class:

```text
bird
```

This means the model was trained as a **one-class object detector**.

Instead of asking the model to identify the exact bird species, the goal was simply:

```text
Detect whether a bird is present and draw a bounding box around it.
```

So during dataset preparation, the different bird species labels were collapsed into a single class:

```text
bird
```

This made the model simpler and more suitable for a first deployment on the Coral Dev Board Micro.

---

## Downloading the Dataset

The dataset can be downloaded manually from Kaggle:

```text
https://www.kaggle.com/datasets/sovitrath/cub-200-bird-species-xml-detection-dataset
```

Or using the Kaggle CLI:

```bash
kaggle datasets download -d sovitrath/cub-200-bird-species-xml-detection-dataset
```

After downloading, unzip the dataset and arrange or reference the files according to the structure expected by the training notebook.

---

## Notes on Dataset Availability

The full dataset is not included directly in this repository.

This is to avoid unnecessary repository size issues and to respect the original dataset source and licensing conditions.

Users who want to reproduce the training process should download the dataset directly from Kaggle using the link above.

---

## Use in the Training Notebook

The Colab training notebook uses this dataset to:

1. Load the bird images and XML annotations
2. Convert the annotations into the training format required by TensorFlow Object Detection API
3. Collapse all classes into a single `bird` class
4. Train an SSD MobileNet V2 FPNLite object detection model
5. Export the trained model
6. Convert it to INT8 TensorFlow Lite
7. Compile it for the Edge TPU
8. Produce the final firmware-ready model:

```text
model_int8_edgetpu.tflite
```

---

## Important Note

The model trained from this dataset is a working experimental model, but it may still produce loose bounding boxes or false detections in some conditions.

Future improvements may include:

```text
adding more background images
adding negative samples
improving annotation quality
training for more steps
testing with real camera scenes
improving threshold selection
```

This dataset was used as the foundation for proving that a custom-trained bird detector could be deployed on the Coral Dev Board Micro.
