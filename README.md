# Coral Micro Custom Bird Detector 🐦

Custom bird object detection on the **Google Coral Dev Board Micro**, built from Shawn Hymel’s Coral Micro object detection work and extended with a new training pipeline, custom bird model, updated firmware, and a browser-based detection viewer.

This project documents my work adapting the Coral Dev Board Micro object detection firmware to run a **custom-trained one-class bird detector**.

The model detects:

```text
bird
```

The board serves:

```text
/camera_stream  -> JPEG camera frame
/bboxes         -> detection results as JSON
/               -> index.html browser interface
```

The browser page fetches the camera frame and JSON bounding boxes, then draws the result on a canvas.

---

## Project Status

This project is currently a working experimental build.

The custom model runs on the Coral Dev Board Micro and produces detections. The firmware loads the Edge TPU compiled model, runs inference, serves camera images, and exposes bounding boxes through a JSON endpoint.

Current known behaviour:

* The model works.
* The firmware can detect birds.
* The current detection threshold is intentionally low.
* Some detections appear around scores like `0.33` because the threshold is currently set to `0.30`.
* The current firmware loop is slower than ideal and still needs optimization.
* Some boxes may appear loose or full-frame depending on the model output.
* The project is still being improved.

The current threshold is configurable in the firmware:

```cpp
static constexpr float score_threshold = 0.30f;
```

This lower threshold was useful during debugging because it allowed us to confirm that the trained model was working on the board. For a cleaner production result, this value can be increased later, for example:

```cpp
static constexpr float score_threshold = 0.50f;
```

---

## Background

This work builds on Shawn Hymel’s excellent tutorial and project:

**Intro to the Google Coral Dev Board Micro: Custom Object Detection**
https://www.digikey.com/en/maker/projects/intro-to-the-google-coral-dev-board-micro-custom-object-detection/a8f6695940bf4c74a900e06bce3feacd

The original tutorial demonstrates how to train a custom object detection model and deploy it on the **Google Coral Dev Board Micro** using the FreeRTOS-based `coralmicro` SDK.

This repository extends that work by training and deploying a new custom bird detector and updating the firmware to match the new model output structure.

---

## Credits and Acknowledgements

Special credit goes to:

### Shawn Hymel

For the original Coral Dev Board Micro object detection tutorial, firmware structure, browser-based object detection interface, and the excellent learning path that made this project possible.

Original tutorial:

```text
https://www.digikey.com/en/maker/projects/intro-to-the-google-coral-dev-board-micro-custom-object-detection/a8f6695940bf4c74a900e06bce3feacd
```

Original GitHub project referenced in the tutorial:

```text
https://github.com/ShawnHymel/google-coral-micro-object-detection
```

### Google Coral Team

For the Coral Dev Board Micro, the `coralmicro` SDK, and the Edge TPU tooling that make embedded AI experimentation possible on a microcontroller-class board.

Google Coral / Coral Micro resources:

```text
https://coral.ai/
https://github.com/google-coral/coralmicro
```

### DigiKey / Maker.io

For hosting and publishing the original project tutorial.

---

## What This Project Adds

This project is not just a copy of the original demo. The key additions are:

1. A new custom bird detection model
2. A Colab-based training workflow
3. Dataset preparation for a one-class bird detector
4. INT8 TFLite conversion
5. Edge TPU compilation
6. Updated firmware for the custom model
7. Removal of the old `metadata.hpp` dependency
8. Direct reading of post-processed model outputs
9. External `index.html` browser interface
10. Debugging improvements such as model checksum printing
11. Documentation of the problems encountered and how they were fixed

---

## Hardware Used

* Google Coral Dev Board Micro
* Built-in Coral Micro camera
* USB connection to development computer
* Linux development environment, preferably Ubuntu

The original Coral Micro workflow is Linux-focused because the FreeRTOS-based `coralmicro` SDK setup depends on Linux tooling.

---

## Software Used

Main tools used:

* Google Coral `coralmicro` SDK
* TensorFlow Object Detection API
* TensorFlow Lite
* Edge TPU Compiler
* Google Colab
* Python
* C++
* FreeRTOS
* LittleFS
* Browser-based JavaScript canvas display

---

## Dataset

This project uses the **CUB-200 Bird Species XML Detection Dataset** from Kaggle.

Dataset URL:

```text
https://www.kaggle.com/datasets/sovitrath/cub-200-bird-species-xml-detection-dataset
```

The dataset contains bird images and XML object detection annotations.

For our training workflow, the dataset was downloaded from Kaggle, uploaded to Google Drive, and accessed from the Colab notebook by mounting Google Drive.

Other users can change the notebook to load the dataset differently, such as:

```text
- direct Kaggle download inside Colab
- manual upload to Colab
- Google Drive mount
- local training environment
- cloud VM storage
```

The important part is that the notebook can access the image folders and XML annotation folders.

More dataset details are documented in:

```text
training/DATASET.md
```

---

## Dataset Structure

The training notebook expects a structure similar to:

```text
cub_200_2011_xml/
  train_images/
  train_labels/
  valid_images/
  valid_labels/
```

Where:

```text
train_images/   training images
train_labels/   XML annotations for training images
valid_images/   validation images
valid_labels/   XML annotations for validation images
```

Although the original dataset contains many bird species, this project collapses all of them into one class:

```text
bird
```

This means the model is not trying to identify the exact bird species. It is only trying to detect whether a bird is present and where it is located in the image.

---

## Model

The custom model is based on:

```text
SSD MobileNet V2 FPNLite 320x320
```

The model is trained as a one-class object detector:

```text
class 0 = bird
```

The model is converted to INT8 TensorFlow Lite and compiled for the Edge TPU.

Final firmware-ready model file:

```text
model_int8_edgetpu.tflite
```

Expected path on the Coral Micro LittleFS filesystem:

```text
/model_int8_edgetpu.tflite
```

---

## Important Firmware Change: No More `metadata.hpp`

The original tutorial workflow uses:

```text
model_int8_edgetpu.tflite
metadata.hpp
```

In the original firmware style, `metadata.hpp` is used to help decode the model outputs, including anchor-related information.

In this project, the new model includes TensorFlow Lite detection post-processing. That means the firmware does not need to manually decode anchors from `metadata.hpp`.

So this project removes the dependency on:

```text
metadata.hpp
```

Instead, the firmware reads the final post-processed detection outputs directly from the model.

---

## Model Output Mapping

The model output mapping used by the firmware is:

```text
output 0 = scores
output 1 = boxes
output 2 = num_detections
output 3 = classes
```

The bounding box format is:

```text
[ymin, xmin, ymax, xmax]
```

The values are normalized from `0.0` to `1.0`.

Example:

```json
{
  "score": 0.339844,
  "xmin": 0.000000,
  "ymin": 0.000000,
  "xmax": 1.000000,
  "ymax": 1.000000
}
```

The browser converts these normalized values into canvas pixel coordinates and draws the bounding box.

---

## Firmware Behaviour

The firmware does the following:

1. Boots the Coral Micro
2. Powers and enables the camera
3. Loads `/model_int8_edgetpu.tflite` from LittleFS
4. Opens the Edge TPU
5. Allocates tensors
6. Captures RGB camera frames
7. Copies each frame into the model input tensor
8. Runs inference
9. Reads scores, boxes, classes, and detection count
10. Applies the configured threshold
11. Builds JSON detection output
12. Serves camera frames through `/camera_stream`
13. Serves detection JSON through `/bboxes`
14. Serves the browser interface through `/index.html`

---

## HTTP Routes

The board exposes the following routes over USB networking:

```text
/              serves index.html
/index.html    serves index.html
/camera_stream serves the latest camera frame as JPEG
/bboxes        serves detection results as JSON
```

Typical browser address:

```text
http://10.10.10.1/
```

---

## Browser Interface

The browser interface is handled by:

```text
index.html
```

The page uses a Shawn-style canvas approach:

1. Fetch image from `/camera_stream`
2. Fetch JSON from `/bboxes`
3. Draw image onto a canvas
4. Draw bounding boxes on the same canvas
5. Display score, accepted boxes, and timing information

Using one canvas helps avoid image-overlay alignment problems.

---

## Example Detection JSON

The firmware sends JSON similar to this:

```json
{
  "dtime": 4487,
  "max_score": 0.367188,
  "num_detections": 10,
  "accepted": 1,
  "bboxes": [
    {
      "id": 0,
      "label": "bird",
      "score": 0.367188,
      "xmin": 0.000000,
      "ymin": 0.000000,
      "xmax": 1.000000,
      "ymax": 1.000000
    }
  ]
}
```

Meaning:

```text
dtime          time between inference loops in milliseconds
max_score      highest confidence score from the model
num_detections number of raw detections returned by the model
accepted       number of detections that passed the threshold
bboxes         list of accepted bounding boxes
```

---

## Why It Detects at 0.33

The current threshold is:

```cpp
static constexpr float score_threshold = 0.30f;
```

So if the model returns:

```text
score = 0.33
```

the firmware accepts it because:

```text
0.33 >= 0.30
```

This is intentional for the current development build.

It helps confirm that the custom model works on the board. Later, the threshold can be increased to reduce weak detections.

For example:

```cpp
static constexpr float score_threshold = 0.50f;
```

would require stronger detections before drawing a box.

---

## Current Performance Note

The current firmware is functional but not yet fully optimized.

During testing, the board produced detections, but the loop time was slower than desired. Some logs showed `dtime` values in the range of several seconds.

This means the current project proves the model and firmware pipeline, but performance still needs improvement.

Possible reasons include:

```text
- model size and inference cost
- camera capture time
- JPEG compression time
- USB HTTP serving
- browser fetch loop timing
- firmware task scheduling
- debug serial printing
```

This will be improved in future versions.

---

## Key Issues Encountered

### 1. Old Model Was Still Being Loaded

One of the biggest debugging issues was that the board appeared to be running the new firmware, but the model file in LittleFS was not the expected updated model.

The symptom was that the confidence score stayed extremely low, around:

```text
0.011719
```

even after training a better model.

To debug this, model fingerprint printing was added:

```text
- model file size
- checksum
- first 8 bytes
- last 8 bytes
```

This helped confirm whether the board was loading the correct `model_int8_edgetpu.tflite`.

---

### 2. `metadata.hpp` No Longer Matched the New Model

The original firmware approach expected metadata and anchor decoding.

The new trained model uses post-processed detection outputs, so the firmware had to be changed to read the model outputs directly.

The solution was to remove the `metadata.hpp` dependency and use:

```text
scores
boxes
num_detections
classes
```

directly from the TFLite output tensors.

---

### 3. Output Tensor Order Was Different Than Expected

The output tensors had to be inspected carefully.

The confirmed mapping was:

```text
output 0 = scores
output 1 = boxes
output 2 = num_detections
output 3 = classes
```

Getting this wrong would result in incorrect scores, broken boxes, or no useful detections.

---

### 4. Bounding Boxes Were Not Showing in the Browser

At one point, the serial logs showed that detections were being produced, but the browser did not show boxes correctly.

The issue was traced to the display layer.

The fix was to use a canvas-based browser approach where the image and the bounding boxes are drawn on the same canvas.

---

### 5. Full-Frame Boxes Were Hard to See

Sometimes the model returned a box like:

```text
xmin = 0
ymin = 0
xmax = 1
ymax = 1
```

That means the box sits directly on the edge of the image.

The HTML was updated to draw edge-touching boxes slightly inside the canvas so that full-frame detections are visible.

---

### 6. Low Threshold During Debugging

The threshold was reduced to:

```cpp
0.30
```

This was done to confirm that the model was working.

This is not necessarily the final production threshold.

---

## Project Structure

Suggested repository structure:

```text
coral-micro-bird-detector/
│
├── firmware/
│   ├── main.cc
│   └── index.html
│
├── training/
│   ├── coral_bird_ssd_colab_training.ipynb
│   └── DATASET.md
│
├── models/
│   ├── README.md
│   └── model_int8_edgetpu.tflite
│
├── screenshots/
│   ├── no_detection.png
│   └── bird_detected.png
│
├── docs/
│   ├── troubleshooting.md
│   └── serial_logs.md
│
└── README.md
```

---

## Files Expected in LittleFS

The firmware expects:

```text
/model_int8_edgetpu.tflite
/index.html
```

If `index.html` is missing, the firmware will show an error page in the browser.

---

## Getting Started

Start by following Shawn Hymel’s original tutorial to set up the Coral Dev Board Micro development environment:

```text
https://www.digikey.com/en/maker/projects/intro-to-the-google-coral-dev-board-micro-custom-object-detection/a8f6695940bf4c74a900e06bce3feacd
```

That tutorial explains how to:

```text
- install the coralmicro SDK
- clone the original object detection project
- build the firmware
- flash the Coral Micro
- open the browser interface
- view camera streams and bounding boxes
```

This project assumes you already have the Coral Micro SDK environment working.

---

## Basic Setup Flow

Clone the Coral Micro SDK:

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone --recurse-submodules -j8 https://github.com/google-coral/coralmicro
cd coralmicro
bash setup.sh
```

Clone this project:

```bash
cd ~/Projects
git clone <your-repository-url>
cd <your-repository-name>/firmware
```

Create the symbolic link to the Coral Micro SDK:

```bash
ln -s ~/Projects/coralmicro/ coralmicro
```

Build:

```bash
cmake -B build/ -S .
make -C build/ -j4
```

Flash:

```bash
python3 coralmicro/scripts/flashtool.py --build_dir build/ --elf_path build/coralmicro-app
```

Open the board in the browser:

```text
http://10.10.10.1/
```

---

## Flashing During Development

When changing only firmware code and not updating the model or HTML files, you may use:

```bash
python3 coralmicro/scripts/flashtool.py --build_dir build/ --elf_path build/coralmicro-app --nodata
```

Do not use `--nodata` if you changed:

```text
model_int8_edgetpu.tflite
index.html
```

Those files need to be copied into LittleFS.

---

## Serial Debugging

Open the serial monitor:

```bash
picocom /dev/ttyACM0 -b 115200
```

Expected boot message:

```text
BOOT: Bird Detector External Index Build
```

Useful debug output includes:

```text
Model checksum
First 8 model bytes
Last 8 model bytes
Input image size
Output mapping
score_threshold
jpeg_quality
html_path
max_score
accepted
dtime
```

Example:

```text
frame=20 dtime=4487 num_detections=10 max_score=0.367188 accepted=1 threshold=0.300000
```

This means the model returned a valid detection above the current threshold.

---

## Training Workflow

The training notebook handles:

1. Dataset loading
2. XML annotation parsing
3. One-class label conversion
4. TFRecord creation
5. Model training
6. Exporting SavedModel
7. INT8 TFLite conversion
8. Edge TPU compilation
9. Preparing the firmware-ready model file

Final model file:

```text
model_int8_edgetpu.tflite
```

---

## Current Firmware Configuration

Important configuration values in `main.cc`:

```cpp
constexpr char kModelPath[] = "/model_int8_edgetpu.tflite";
constexpr char kHtmlPath[] = "/index.html";

static constexpr float score_threshold = 0.30f;
static constexpr int jpeg_quality = 50;
static constexpr int inference_loop_delay_ms = 5;
static constexpr size_t max_bboxes = 5;
```

---

## How to Improve the Model

The current model works, but better results will require better training data and tuning.

Recommended improvements:

```text
- add negative/background images
- improve bounding box annotation quality
- train for more steps
- test different score thresholds
- reduce false positives
- collect real Coral Micro camera images
- train with images closer to the final deployment environment
```

---

## How to Improve Firmware Speed

Possible future optimizations:

```text
- profile camera capture time
- profile model inference time
- profile JPEG compression time
- reduce JPEG quality during testing
- reduce browser polling frequency
- reduce debug printing
- test smaller models
- avoid unnecessary memory copies
```

---

## Known Limitations

Current limitations:

```text
- inference loop is slower than desired
- low threshold may accept weak detections
- model sometimes produces loose boxes
- full-frame detections may appear
- trained model is experimental
- not yet optimized for production deployment
```

---

## Why This Project Matters

This project shows the full journey of taking an embedded AI idea from a public tutorial into a custom working deployment.

It covers:

```text
- dataset preparation
- model training
- model conversion
- Edge TPU compilation
- firmware modification
- browser visualization
- serial debugging
- model deployment on hardware
```

The most important lesson was that embedded AI is not just about training a model. The complete system matters:

```text
dataset -> model -> conversion -> firmware -> hardware -> browser -> debugging
```

---

## Roadmap

Planned next steps:

```text
- clean up the training notebook
- add model checksum verification notes
- add screenshots
- add demo video
- add troubleshooting guide
- improve model accuracy
- optimize firmware speed
- publish Hashnode blog
- share LinkedIn post and credit Shawn Hymel
```

---

## Screenshots

Example captures from the device and browser interface. See the `screenshots/` folder for full-resolution images.

- ![Detection example](screenshots/detection.png)
- ![Devboard](screenshots/devboard.png)
- ![No detection](screenshots/no-detection.png)
- ![Coral Micro photo](screenshots/A300_GOO_CORAL_MICRO_01.jpg)



## License and Attribution

This project is an educational and experimental extension of Shawn Hymel’s Coral Dev Board Micro custom object detection work.

Please refer to the original project and tutorial for their respective licenses and attribution requirements.

Original tutorial:

```text
https://www.digikey.com/en/maker/projects/intro-to-the-google-coral-dev-board-micro-custom-object-detection/a8f6695940bf4c74a900e06bce3feacd
```

Original repository:

```text
https://github.com/ShawnHymel/google-coral-micro-object-detection
```

Google Coral:

```text
https://coral.ai/
```

Coral Micro SDK:

```text
https://github.com/google-coral/coralmicro
```

---

## Author

Built and documented by **Jerry Denou**.

GitHub:

```text
https://github.com/<your-github-username>
```

LinkedIn:

```text
https://www.linkedin.com/in/<your-linkedin-profile>
```

---

## Final Note

This project is still evolving, but the core idea works:

```text
A custom-trained bird detector can run on the Google Coral Dev Board Micro.
```

The current model works, the firmware reads the new model outputs directly, and the browser interface can display camera frames and detections.

More improvements will follow.
