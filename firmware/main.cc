/**
 * Bird Object Detection with HTTP server over USB
 *
 * Firmware for Coral Dev Board Micro / Coral Micro.
 *
 * Custom model:
 *   SSD MobileNet V2 FPNLite 320x320
 *   One class: bird
 *   INT8 TFLite compiled for Edge TPU
 *
 * Expected model file in LittleFS:
 *   /model_int8_edgetpu.tflite
 *
 * This firmware serves a built-in web page.
 *
 * Output mapping confirmed from Colab:
 *   output 0 = scores         [1, 10]
 *   output 1 = boxes          [1, 10, 4]
 *   output 2 = num_detections [1]
 *   output 3 = classes        [1, 10]
 *
 * Box format:
 *   [ymin, xmin, ymax, xmax], normalized 0.0 to 1.0
 */

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

#include "libs/base/filesystem.h"
#include "libs/base/http_server.h"
#include "libs/base/led.h"
#include "libs/base/strings.h"
#include "libs/base/utils.h"
#include "libs/camera/camera.h"
#include "libs/libjpeg/jpeg.h"
#include "libs/tensorflow/utils.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tpu/edgetpu_op.h"

#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
#include "third_party/freertos_kernel/include/semphr.h"

#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"

#define ENABLE_HTTP_SERVER 1
#define DEBUG 1
#define DEBUG_HTTP 0

namespace coralmicro {
namespace {

// Camera rotation.
// Keep k270 because your earlier firmware used it.
// Change only if the image appears rotated wrongly.
constexpr auto camRotation = CameraRotation::k270;

// File paths
constexpr char kModelPath[] = "/model_int8_edgetpu.tflite";
constexpr char kCameraStreamUrlPrefix[] = "/camera_stream";
constexpr char kBoundingBoxPrefix[] = "/bboxes";

// Tensor arena
constexpr int kTensorArenaSize = 8 * 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);

// Shared image data
static std::vector<uint8_t>* img_ptr = nullptr;
static SemaphoreHandle_t img_mutex = nullptr;
static SemaphoreHandle_t bbox_mutex = nullptr;

static int img_width = 0;
static int img_height = 0;

#if ENABLE_HTTP_SERVER
static std::vector<uint8_t>* img_copy = nullptr;
static bool img_ready = false;
#endif

// Detection threshold.
// Kept at 0.30f as requested.
static constexpr float score_threshold = 0.30f;

// JPEG quality.
// Kept stable.
static constexpr int jpeg_quality = 50;

// Delay to give HTTP server time to run.
// Kept stable.
static constexpr int inference_loop_delay_ms = 5;

// Maximum number of boxes to send to browser
static constexpr size_t max_bboxes = 5;

// JSON buffer size
static constexpr unsigned int bbox_buf_size = 100 + (max_bboxes * 240) + 1;
static char bbox_buf[bbox_buf_size];

// Function declarations
void Blink(unsigned int num, unsigned int delay_ms);

uint32_t CalculateChecksum(const std::vector<uint8_t>& data) {
  uint32_t checksum = 0;

  for (size_t i = 0; i < data.size(); ++i) {
    checksum = (checksum * 31) + data[i];
  }

  return checksum;
}

void PrintModelFingerprint(const std::vector<uint8_t>& model) {
  uint32_t checksum = CalculateChecksum(model);

  printf("Model checksum: %lu\r\n", static_cast<unsigned long>(checksum));

  printf("First 8 model bytes: ");
  for (size_t i = 0; i < model.size() && i < 8; ++i) {
    printf("%02X ", model[i]);
  }
  printf("\r\n");

  printf("Last 8 model bytes: ");
  if (model.size() >= 8) {
    for (size_t i = model.size() - 8; i < model.size(); ++i) {
      printf("%02X ", model[i]);
    }
  }
  printf("\r\n");

  fflush(stdout);
}

#if ENABLE_HTTP_SERVER

std::vector<uint8_t> TextToBytes(const char* text) {
  return std::vector<uint8_t>(text, text + std::strlen(text));
}

constexpr char kFallbackIndexHtml[] = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Coral Bird Detector</title>

  <script type="text/javascript">
    // Shawn-style canvas approach:
    // 1. Fetch image from /camera_stream
    // 2. Fetch bbox JSON from /bboxes
    // 3. Draw image on canvas
    // 4. Draw boxes on the same canvas

    const imgUrl = "/camera_stream";
    const bboxUrl = "/bboxes";

    const fetchImageTimeout = 3000;
    const fetchBboxTimeout = 3000;
    const loopDelayMs = 50;

    let rawImageData = null;

    function sleep(ms) {
      return new Promise((resolve) => setTimeout(resolve, ms));
    }

    function timeout(ms, promise) {
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          reject(new Error("Timeout after " + ms + " ms"));
        }, ms);

        promise.then(
          (value) => {
            clearTimeout(timer);
            resolve(value);
          },
          (error) => {
            clearTimeout(timer);
            reject(error);
          }
        );
      });
    }

    function extractFirstJsonObject(text) {
      const start = text.indexOf("{");
      if (start < 0) {
        throw new Error("No JSON object found");
      }

      let depth = 0;
      let inString = false;
      let escaped = false;

      for (let i = start; i < text.length; i++) {
        const ch = text[i];

        if (escaped) {
          escaped = false;
          continue;
        }

        if (ch === "\\") {
          escaped = true;
          continue;
        }

        if (ch === '"') {
          inString = !inString;
          continue;
        }

        if (!inString) {
          if (ch === "{") {
            depth++;
          } else if (ch === "}") {
            depth--;

            if (depth === 0) {
              return text.substring(start, i + 1);
            }
          }
        }
      }

      throw new Error("Incomplete JSON object");
    }

    function parseBboxJson(text) {
      try {
        return JSON.parse(text);
      } catch (e) {
        const clean = extractFirstJsonObject(text);
        return JSON.parse(clean);
      }
    }

    function drawBoundingBoxes(ctx, bboxes, canvas) {
      if (!bboxes || bboxes.length === 0) {
        return;
      }

      bboxes.forEach((bbox) => {
        const score = Number(bbox.score || 0);
        const label = (bbox.label || "bird") + " " + score.toFixed(2);

        let xmin = Number(bbox.xmin) * canvas.width;
        let ymin = Number(bbox.ymin) * canvas.height;
        let xmax = Number(bbox.xmax) * canvas.width;
        let ymax = Number(bbox.ymax) * canvas.height;

        // Keep full-frame or edge-touching boxes visible.
        const inset = 8;

        xmin = Math.max(xmin, inset);
        ymin = Math.max(ymin, inset);
        xmax = Math.min(xmax, canvas.width - inset);
        ymax = Math.min(ymax, canvas.height - inset);

        const boxW = xmax - xmin;
        const boxH = ymax - ymin;

        if (boxW <= 5 || boxH <= 5) {
          return;
        }

        // Outer red box.
        ctx.lineWidth = 6;
        ctx.strokeStyle = "#ff0000";
        ctx.strokeRect(xmin, ymin, boxW, boxH);

        // Inner green box.
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#00ff00";
        ctx.strokeRect(xmin + 3, ymin + 3, boxW - 6, boxH - 6);

        // Label.
        ctx.font = "bold 20px Arial";
        const textWidth = ctx.measureText(label).width + 14;
        const labelHeight = 28;
        const labelY = Math.max(0, ymin - labelHeight);

        ctx.fillStyle = "#ff0000";
        ctx.fillRect(xmin, labelY, textWidth, labelHeight);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, xmin + 7, labelY + 21);
      });
    }

    function saveImage() {
      const imageLabel = document.getElementById("image-label").value || "image";

      const randomHex = Math.floor(Math.random() * 0x100000000)
        .toString(16)
        .padStart(8, "0");

      if (rawImageData) {
        const imageBlob = new Blob([rawImageData], { type: "image/jpeg" });
        const filename = imageLabel + "." + randomHex + ".jpg";

        const a = document.createElement("a");
        a.href = URL.createObjectURL(imageBlob);
        a.download = filename;
        a.style.display = "none";

        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
      } else {
        console.error("No raw image data available.");
      }
    }

    async function fetchImageBlob() {
      const response = await timeout(
        fetchImageTimeout,
        fetch(imgUrl + "?t=" + Date.now())
      );

      return await timeout(fetchImageTimeout, response.blob());
    }

    async function fetchBboxes() {
      const response = await timeout(
        fetchBboxTimeout,
        fetch(bboxUrl + "?t=" + Date.now())
      );

      const text = await timeout(fetchBboxTimeout, response.text());

      document.getElementById("json-output").textContent = text;

      return parseBboxJson(text);
    }

    async function drawImageAndBoxes(imageBlob, bboxInfo) {
      const canvas = document.getElementById("cam_canvas");
      const ctx = canvas.getContext("2d");
      const img = new Image();

      return new Promise((resolve, reject) => {
        img.onload = () => {
          const zoom = Number(document.getElementById("image-zoom").value || 1);

          canvas.width = img.width * zoom;
          canvas.height = img.height * zoom;

          ctx.clearRect(0, 0, canvas.width, canvas.height);

          // Draw image first.
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

          // Draw bounding boxes on the same canvas.
          if (bboxInfo && bboxInfo.bboxes) {
            drawBoundingBoxes(ctx, bboxInfo.bboxes, canvas);
          }

          const fps = bboxInfo && bboxInfo.dtime > 0
            ? 1000 / Number(bboxInfo.dtime)
            : 0;

          const maxScore = Number(bboxInfo.max_score || 0);
          const accepted = Number(bboxInfo.accepted || 0);
          const dtime = Number(bboxInfo.dtime || 0);

          document.getElementById("dynamic-fps-label").textContent =
            "FPS: " + fps.toFixed(2) +
            " | max_score: " + maxScore.toFixed(3) +
            " | accepted: " + accepted +
            " | dtime: " + dtime + "ms";

          URL.revokeObjectURL(img.src);
          resolve();
        };

        img.onerror = reject;
        img.src = URL.createObjectURL(imageBlob);
      });
    }

    async function updateImage() {
      const saveImageBtn = document.getElementById("save-image-button");
      saveImageBtn.addEventListener("click", saveImage);

      while (true) {
        try {
          const imageBlob = await fetchImageBlob();

          rawImageData = await imageBlob.arrayBuffer();

          const bboxInfo = await fetchBboxes();

          await drawImageAndBoxes(imageBlob, bboxInfo);
        } catch (error) {
          console.error(error);

          document.getElementById("dynamic-fps-label").textContent =
            "Error: " + error;
        }

        await sleep(loopDelayMs);
      }
    }
  </script>

  <style>
    body {
      margin: 0;
      padding: 0;
      background: #111111;
      color: #fd5e4d;
      font-family: Arial, sans-serif;
    }

    #main-container {
      border: 1px solid #53bfc1;
      max-width: 100%;
    }

    #coral-cam-title-container {
      white-space: nowrap;
      height: 45px;
      background: #fd5e4d;
      border-bottom: 1px solid #53bfc1;
    }

    .coral-cam-title {
      line-height: 45px;
      font-size: 30px;
      display: inline-block;
      color: #f5d0cb;
      padding-left: 10px;
    }

    #settings-save-menu {
      height: 50px;
      background: #f5d0cb;
      border-top: 1px solid #53bfc1;
      color: #000000;
    }

    #dynamic-fps-label {
      min-height: 30px;
      color: #000000;
      background: #f5d0cb;
      padding-left: 10px;
      line-height: 30px;
    }

    .input-label {
      padding-left: 10px;
    }

    #cam_canvas {
      display: block;
      background: #000000;
      max-width: 100%;
    }

    #json-output {
      background: #222222;
      color: #ffffff;
      padding: 10px;
      white-space: pre-wrap;
      word-wrap: break-word;
      font-size: 12px;
      max-height: 180px;
      overflow-y: auto;
    }
  </style>
</head>

<body id="body" onload="updateImage()">
  <div id="main-container">
    <div id="coral-cam-title-container">
      <label class="coral-cam-title">Coral Bird Detector</label>
    </div>

    <div id="settings-save-menu">
      <div style="margin-top: 10px"></div>

      <label for="image-zoom" class="input-label">Zoom:</label>
      <input id="image-zoom" type="number" style="width: 40px;" required value="1">

      <label for="image-label" class="input-label">Label:</label>
      <input id="image-label" type="text" required value="bird">

      <button id="save-image-button">Save Image</button>
    </div>

    <div id="dynamic-fps-label">
      FPS: N/A
    </div>

    <canvas id="cam_canvas"></canvas>

    <h3 style="padding-left:10px;">Detection JSON</h3>
    <pre id="json-output">Waiting for /bboxes...</pre>
  </div>
</body>
</html>
)rawliteral";

/**
 * HTTP request handler.
 */
HttpServer::Content UriHandler(const char* uri) {
  if (uri == nullptr) {
    return {};
  }

#if DEBUG_HTTP
  printf("HTTP request: %s\r\n", uri);
  fflush(stdout);
#endif

  // Serve built-in HTML page.
  if (std::strcmp(uri, "/") == 0 ||
      StrEndsWith(uri, "index.html") ||
      StrEndsWith(uri, "index.shtml") ||
      StrEndsWith(uri, "coral_micro_camera.html")) {
    return TextToBytes(kFallbackIndexHtml);
  }

  // Serve camera stream.
  //
  // Optimization:
  // Copy the frame under mutex, release mutex, then JPEG compress outside.
  // This avoids blocking the inference loop during JPEG compression.
  if (std::strstr(uri, kCameraStreamUrlPrefix) != nullptr) {
    std::vector<uint8_t> jpeg;
    std::vector<uint8_t> frame_snapshot;
    int local_width = 0;
    int local_height = 0;
    bool have_frame = false;

    if (img_mutex != nullptr &&
        xSemaphoreTake(img_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
      if (img_ready &&
          img_copy != nullptr &&
          img_width > 0 &&
          img_height > 0) {
        frame_snapshot.resize(img_copy->size());

        std::memcpy(
          frame_snapshot.data(),
          img_copy->data(),
          frame_snapshot.size()
        );

        local_width = img_width;
        local_height = img_height;
        have_frame = true;
      }

      xSemaphoreGive(img_mutex);
    }

    if (have_frame) {
      JpegCompressRgb(
        frame_snapshot.data(),
        local_width,
        local_height,
        jpeg_quality,
        &jpeg
      );
    }

    return jpeg;
  }

  // Serve bounding box JSON.
  if (std::strstr(uri, kBoundingBoxPrefix) != nullptr) {
    char bbox_info_copy[bbox_buf_size];
    std::vector<uint8_t> bbox_info_bytes;

    bbox_info_copy[0] = '\0';

    if (bbox_mutex != nullptr &&
        xSemaphoreTake(bbox_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
      std::strncpy(bbox_info_copy, bbox_buf, bbox_buf_size - 1);
      bbox_info_copy[bbox_buf_size - 1] = '\0';

      xSemaphoreGive(bbox_mutex);
    } else {
      std::snprintf(
        bbox_info_copy,
        bbox_buf_size,
        "{\"dtime\":0,\"max_score\":0,\"num_detections\":0,\"accepted\":0,\"bboxes\":[]}"
      );
    }

    bbox_info_bytes.assign(
      bbox_info_copy,
      bbox_info_copy + std::strlen(bbox_info_copy)
    );

    return bbox_info_bytes;
  }

  return {};
}

#endif

/**
 * Inference task.
 */
[[noreturn]] void InferenceTask(void* param) {
  (void)param;

  unsigned long dtime = 0;
  unsigned long timestamp = 0;
  unsigned long timestamp_prev =
    xTaskGetTickCount() * (1000 / configTICK_RATE_HZ);

  unsigned long frame_count = 0;

  printf("InferenceTask started\r\n");
  printf("Loading model: %s\r\n", kModelPath);
  fflush(stdout);

  // Load model from LittleFS
  std::vector<uint8_t> model;

  if (!LfsReadFile(kModelPath, &model)) {
    printf("ERROR: Failed to load model\r\n");
    printf("Expected file: %s\r\n", kModelPath);
    printf("Check that model_int8_edgetpu.tflite is in LittleFS.\r\n");
    fflush(stdout);

    while (true) {
      Blink(5, 150);
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }

  printf(
    "Model loaded successfully (%u bytes)\r\n",
    static_cast<unsigned int>(model.size())
  );
  PrintModelFingerprint(model);
  fflush(stdout);

  // Open Edge TPU
  printf("Opening Edge TPU...\r\n");
  fflush(stdout);

  auto tpu_context = EdgeTpuManager::GetSingleton()->OpenDevice();

  if (!tpu_context) {
    printf("ERROR: Failed to get Edge TPU context\r\n");
    fflush(stdout);

    while (true) {
      Blink(6, 150);
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }

  printf("Edge TPU opened\r\n");
  fflush(stdout);

  // TFLite Micro error reporter
  tflite::MicroErrorReporter error_reporter;

  // Resolver.
  // These ops are required by the custom INT8 SSD MobileNet model.
  // PACK was the missing op that caused AllocateTensors to fail earlier.
  tflite::MicroMutableOpResolver<11> resolver;

  resolver.AddAdd();
  resolver.AddConcatenation();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddDequantize();
  resolver.AddDetectionPostprocess();
  resolver.AddLogistic();
  resolver.AddPack();
  resolver.AddQuantize();
  resolver.AddReshape();

  // Edge TPU custom operation.
  resolver.AddCustom(kCustomOp, RegisterCustomOp());

  // Create interpreter
  tflite::MicroInterpreter interpreter(
    tflite::GetModel(model.data()),
    resolver,
    tensor_arena,
    kTensorArenaSize,
    &error_reporter
  );

  printf("Allocating tensors...\r\n");
  fflush(stdout);

  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("ERROR: AllocateTensors failed\r\n");
    fflush(stdout);

    while (true) {
      Blink(7, 150);
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }

  printf("Tensors allocated\r\n");
  fflush(stdout);

  if (interpreter.inputs().size() != 1) {
    printf("ERROR: Model must have exactly one input tensor\r\n");
    fflush(stdout);

    while (true) {
      Blink(8, 150);
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }

  // Input tensor
  TfLiteTensor* input_tensor = interpreter.input_tensor(0);

  img_height = input_tensor->dims->data[1];
  img_width = input_tensor->dims->data[2];

  printf("Input image size: %d x %d\r\n", img_width, img_height);
  printf("Input tensor type: %d\r\n", input_tensor->type);
  printf("Input scale: %f\r\n", input_tensor->params.scale);
  printf("Input zero point: %d\r\n", input_tensor->params.zero_point);
  fflush(stdout);

  img_ptr = new std::vector<uint8_t>(
    img_height * img_width * CameraFormatBpp(CameraFormat::kRgb)
  );

#if ENABLE_HTTP_SERVER
  img_copy = new std::vector<uint8_t>(img_ptr->size(), 0);
#endif

  // Output tensors.
  //
  // Mapping from Colab inspection:
  // output 0 = scores
  // output 1 = boxes
  // output 2 = num_detections
  // output 3 = classes
  TfLiteTensor* tensor_scores = interpreter.output_tensor(0);
  TfLiteTensor* tensor_bboxes = interpreter.output_tensor(1);
  TfLiteTensor* tensor_num_detections = interpreter.output_tensor(2);
  TfLiteTensor* tensor_classes = interpreter.output_tensor(3);

  unsigned int max_detections = tensor_scores->dims->data[1];
  unsigned int num_coords = tensor_bboxes->dims->data[2];

#if DEBUG
  printf("Output mapping:\r\n");
  printf("  output 0: scores\r\n");
  printf("  output 1: boxes\r\n");
  printf("  output 2: num_detections\r\n");
  printf("  output 3: classes\r\n");
  printf("max_detections: %u\r\n", max_detections);
  printf("num_coords: %u\r\n", num_coords);
  printf("score tensor bytes: %d\r\n", tensor_scores->bytes);
  printf("bbox tensor bytes: %d\r\n", tensor_bboxes->bytes);
  printf("num_detections tensor bytes: %d\r\n", tensor_num_detections->bytes);
  printf("classes tensor bytes: %d\r\n", tensor_classes->bytes);
  printf("score_threshold: %f\r\n", score_threshold);
  printf("jpeg_quality: %d\r\n", jpeg_quality);
  fflush(stdout);
#endif

  printf("Entering inference loop\r\n");
  fflush(stdout);

  while (true) {
    std::vector<std::vector<float>> bbox_list;

    float max_score = 0.0f;
    int num_detections = 0;

    timestamp = xTaskGetTickCount() * (1000 / configTICK_RATE_HZ);
    dtime = timestamp - timestamp_prev;
    timestamp_prev = timestamp;

    LedSet(Led::kUser, true);

    CameraFrameFormat fmt{
      CameraFormat::kRgb,
      CameraFilterMethod::kBilinear,
      camRotation,
      img_height,
      img_width,
      false,
      img_ptr->data(),
      true
    };

    // Capture frame.
    if (!CameraTask::GetSingleton()->GetFrame({fmt})) {
      printf("ERROR: Could not capture frame from camera\r\n");
      fflush(stdout);

      LedSet(Led::kUser, false);
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    LedSet(Led::kUser, false);

    // Copy camera image into model input.
    std::memcpy(
      tflite::GetTensorData<uint8_t>(input_tensor),
      img_ptr->data(),
      img_ptr->size()
    );

    // Run inference.
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("ERROR: Inference failed\r\n");
      fflush(stdout);

      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    // Read model outputs.
    float* scores = tensor_scores->data.f;
    float* boxes = tensor_bboxes->data.f;
    float* num_detections_data = tensor_num_detections->data.f;
    float* classes = tensor_classes->data.f;

    num_detections = static_cast<int>(num_detections_data[0]);

    if (num_detections < 0) {
      num_detections = 0;
    }

    if (num_detections > static_cast<int>(max_detections)) {
      num_detections = static_cast<int>(max_detections);
    }

    // Read final detection results directly.
    // boxes format:
    //   [ymin, xmin, ymax, xmax]
    //
    // class 0 = bird
    for (int i = 0; i < num_detections; ++i) {
      float score = scores[i];

      if (score > max_score) {
        max_score = score;
      }

      if (score < score_threshold) {
        continue;
      }

      int class_id = static_cast<int>(classes[i]);

      float ymin = boxes[(i * 4) + 0];
      float xmin = boxes[(i * 4) + 1];
      float ymax = boxes[(i * 4) + 2];
      float xmax = boxes[(i * 4) + 3];

      // Clamp values to 0.0 - 1.0
      xmin = std::max(std::min(xmin, 1.0f), 0.0f);
      ymin = std::max(std::min(ymin, 1.0f), 0.0f);
      xmax = std::max(std::min(xmax, 1.0f), 0.0f);
      ymax = std::max(std::min(ymax, 1.0f), 0.0f);

      // Ignore invalid boxes.
      if (xmax <= xmin || ymax <= ymin) {
        continue;
      }

      bbox_list.push_back({
        static_cast<float>(class_id),
        score,
        ymin,
        xmin,
        ymax,
        xmax
      });
    }

#if ENABLE_HTTP_SERVER
    // Copy latest frame for HTTP server.
    // This is the only part protected by img_mutex.
    // JPEG compression happens in the HTTP handler outside the mutex.
    if (img_mutex != nullptr &&
        xSemaphoreTake(img_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
      std::memcpy(
        img_copy->data(),
        img_ptr->data(),
        img_ptr->size()
      );

      img_ready = true;
      xSemaphoreGive(img_mutex);
    }
#endif

    frame_count++;

    // Sort detections by score.
    std::sort(
      bbox_list.begin(),
      bbox_list.end(),
      [](const std::vector<float>& a, const std::vector<float>& b) {
        return a[1] > b[1];
      }
    );

    size_t num_bboxes_output =
      (bbox_list.size() < max_bboxes) ? bbox_list.size() : max_bboxes;

    // Build JSON for web page.
    std::string bbox_string = "{";

    bbox_string += "\"dtime\": ";
    bbox_string += std::to_string(dtime);

    bbox_string += ", \"max_score\": ";
    bbox_string += std::to_string(max_score);

    bbox_string += ", \"num_detections\": ";
    bbox_string += std::to_string(num_detections);

    bbox_string += ", \"accepted\": ";
    bbox_string += std::to_string(static_cast<unsigned int>(num_bboxes_output));

    bbox_string += ", \"bboxes\": [";

    for (unsigned int i = 0; i < num_bboxes_output; ++i) {
      int class_id = static_cast<int>(bbox_list[i][0]);

      bbox_string += "{\"id\": ";
      bbox_string += std::to_string(class_id);

      bbox_string += ", \"label\": \"bird\"";

      bbox_string += ", \"score\": ";
      bbox_string += std::to_string(bbox_list[i][1]);

      bbox_string += ", \"xmin\": ";
      bbox_string += std::to_string(bbox_list[i][3]);

      bbox_string += ", \"ymin\": ";
      bbox_string += std::to_string(bbox_list[i][2]);

      bbox_string += ", \"xmax\": ";
      bbox_string += std::to_string(bbox_list[i][5]);

      bbox_string += ", \"ymax\": ";
      bbox_string += std::to_string(bbox_list[i][4]);

      bbox_string += "}";

      if (i != num_bboxes_output - 1) {
        bbox_string += ", ";
      }
    }

    bbox_string += "]}";

    // Prevent buffer overflow.
    if (bbox_string.length() >= bbox_buf_size) {
      printf("ERROR: Bounding box JSON string too long\r\n");
      fflush(stdout);

      vTaskDelay(pdMS_TO_TICKS(inference_loop_delay_ms));
      continue;
    }

    // Update shared bbox JSON.
    if (bbox_mutex != nullptr &&
        xSemaphoreTake(bbox_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
      std::strncpy(bbox_buf, bbox_string.c_str(), bbox_buf_size - 1);
      bbox_buf[bbox_buf_size - 1] = '\0';

      xSemaphoreGive(bbox_mutex);
    }

#if DEBUG
    // Do not print every frame; it slows the board and serial output.
    if ((frame_count % 20) == 0) {
      printf(
        "frame=%lu dtime=%lu num_detections=%d max_score=%f accepted=%u threshold=%f\r\n",
        frame_count,
        dtime,
        num_detections,
        max_score,
        static_cast<unsigned int>(num_bboxes_output),
        score_threshold
      );

      printf("%s\r\n", bbox_buf);
      fflush(stdout);
    }
#endif

    // Give HTTP server time to run.
    vTaskDelay(pdMS_TO_TICKS(inference_loop_delay_ms));
  }
}

/**
 * Blink error codes on the status LED.
 */
void Blink(unsigned int num, unsigned int delay_ms) {
  static bool on = false;

  for (unsigned int i = 0; i < num * 2; i++) {
    on = !on;
    coralmicro::LedSet(Led::kStatus, on);
    vTaskDelay(pdMS_TO_TICKS(delay_ms));
  }
}

/**
 * Main application.
 */
void Main() {
  printf("\r\n");
  printf("====================================\r\n");
  printf("BOOT: Bird Detector Shawn Canvas Build\r\n");
  printf("====================================\r\n");
  fflush(stdout);

  // Safe default bbox JSON before first inference.
  std::snprintf(
    bbox_buf,
    bbox_buf_size,
    "{\"dtime\":0,\"max_score\":0,\"num_detections\":0,\"accepted\":0,\"bboxes\":[]}"
  );

  Blink(3, 500);

#if DEBUG
  printf("Object detection inference and HTTP server over USB\r\n");
  fflush(stdout);
#endif

  // Create image mutex.
  img_mutex = xSemaphoreCreateMutex();

  if (img_mutex == NULL) {
    printf("ERROR: Could not create image mutex\r\n");
    fflush(stdout);

    while (true) {
      Blink(2, 100);
    }
  }

  // Create bbox mutex.
  bbox_mutex = xSemaphoreCreateMutex();

  if (bbox_mutex == NULL) {
    printf("ERROR: Could not create bbox mutex\r\n");
    fflush(stdout);

    while (true) {
      Blink(2, 100);
    }
  }

  // Start camera.
  printf("Powering camera...\r\n");
  fflush(stdout);

  CameraTask::GetSingleton()->SetPower(true);
  vTaskDelay(pdMS_TO_TICKS(500));

  printf("Enabling camera streaming...\r\n");
  fflush(stdout);

  CameraTask::GetSingleton()->Enable(CameraMode::kStreaming);
  vTaskDelay(pdMS_TO_TICKS(1500));

  printf("Camera should now be ready\r\n");
  fflush(stdout);

#if DEBUG
  printf("Starting inference task\r\n");
  fflush(stdout);
#endif

  xTaskCreate(
    &InferenceTask,
    "InferenceTask",
    configMINIMAL_STACK_SIZE * 40,
    nullptr,
    kAppTaskPriority - 1,
    nullptr
  );

#if ENABLE_HTTP_SERVER
  // Start HTTP server over USB.
  std::string usb_ip;

  if (GetUsbIpAddress(&usb_ip)) {
#if DEBUG
    printf("Serving on: http://%s\r\n", usb_ip.c_str());
    fflush(stdout);
#endif
  } else {
    printf("WARNING: Could not get USB IP address yet\r\n");
    fflush(stdout);
  }

  HttpServer http_server;
  http_server.AddUriHandler(UriHandler);
  UseHttpServer(&http_server);
#endif

  vTaskSuspend(nullptr);
}

}  // namespace
}  // namespace coralmicro

/**
 * Entrypoint.
 */
extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
}