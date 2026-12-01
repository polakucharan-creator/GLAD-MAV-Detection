
import os
import sys
import cv2
import torch
import numpy as np
import tensorrt as trt

# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
YOLOV5_DIR = os.path.join(PROJECT_DIR, "yolov5")

if YOLOV5_DIR not in sys.path:
    sys.path.insert(0, YOLOV5_DIR)

from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes


class YOLODetector:

    def __init__(self, engine_path, conf_threshold, gpu_id=0):

        print(f"Loading TensorRT engine: {engine_path}")

        if not os.path.exists(engine_path):
            raise FileNotFoundError(
                f"TensorRT engine not found: {engine_path}"
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. TensorRT inference requires a CUDA GPU."
            )

        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise ValueError(
                f"Invalid GPU id {gpu_id}; available GPU count: {torch.cuda.device_count()}"
            )
        torch.cuda.set_device(gpu_id)
        self.gpu_id = gpu_id
        self.device = torch.device(f"cuda:{gpu_id}")
        self.logger = trt.Logger(trt.Logger.WARNING)

        # Deserialize TensorRT engine
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError(
                f"Failed to deserialize engine: {engine_path}"
            )

        self.context = self.engine.create_execution_context()

        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context.")

        # ---------------------------------------
        # Identify TensorRT input and output tensors
        # ---------------------------------------

        self.input_name = None
        self.output_names = []
        self.output_shapes = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)

            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            elif mode == trt.TensorIOMode.OUTPUT:
                self.output_names.append(name)
                self.output_shapes[name] = tuple(
                    self.engine.get_tensor_shape(name)
                )

        if self.input_name is None or not self.output_names:
            raise RuntimeError(
                "Could not identify TensorRT input/output tensors."
            )

        self.input_shape = tuple(
            self.engine.get_tensor_shape(self.input_name)
        )

        # GLAD's YOLOv5 engine exposes one flattened prediction tensor
        # plus three auxiliary feature-map tensors. NMS expects the
        # flattened (1, 25200, 6) tensor.
        self.output_name = next(
            (
                name for name in self.output_names
                if self.output_shapes[name] == (1, 25200, 6)
            ),
            None
        )

        if self.output_name is None:
            raise RuntimeError(
                "Expected flattened YOLO output (1, 25200, 6). "
                f"Available outputs: {self.output_shapes}"
            )

        self.output_shape = self.output_shapes[self.output_name]

        if self.input_shape != (1, 3, 640, 640):
            raise RuntimeError(
                f"Unexpected engine input shape: {self.input_shape}"
            )

        if self.engine.get_tensor_dtype(self.input_name) != trt.float32:
            raise RuntimeError("Expected FP32 TensorRT input.")

        for name in self.output_names:
            if self.engine.get_tensor_dtype(name) != trt.float32:
                raise RuntimeError(
                    f"Expected FP32 TensorRT output for {name}, got "
                    f"{self.engine.get_tensor_dtype(name)}"
                )

        self.conf_threshold = conf_threshold
        self.iou_threshold = 0.4
        self.img_size = 640
        self.stride = 32

        print("TensorRT engine loaded successfully.")
        print("Input:", self.input_name, self.input_shape)
        print("Selected prediction output:", self.output_name, self.output_shape)
        print("All outputs:", self.output_shapes)

    def predict(self, image):

        if image is None or image.size == 0:
            return []

        original = image.copy()

        # ---------------------------------------
        # 1. Preprocessing
        # ---------------------------------------

        processed = letterbox(
            original,
            self.img_size,
            stride=self.stride,
            auto=False
        )[0]

        processed = processed[:, :, ::-1].transpose(2, 0, 1)
        processed = np.ascontiguousarray(processed)

        input_data = processed.astype(np.float32) / 255.0
        input_data = np.expand_dims(input_data, axis=0)

        # Transfer input to GPU
        input_tensor = torch.from_numpy(input_data).to(
            device=self.device,
            dtype=torch.float32
        ).contiguous()

        # Allocate GPU tensors for EVERY engine output.
        # TensorRT execute_async_v3 requires an address for each output,
        # even though GLAD post-processing uses only the flattened output.
        output_tensors = {}

        for name in self.output_names:
            output_tensors[name] = torch.empty(
                self.output_shapes[name],
                device=self.device,
                dtype=torch.float32
            )

        # ---------------------------------------
        # 2. TensorRT inference
        # ---------------------------------------

        self.context.set_tensor_address(
            self.input_name,
            int(input_tensor.data_ptr())
        )

        for name, tensor in output_tensors.items():
            self.context.set_tensor_address(
                name,
                int(tensor.data_ptr())
            )

        stream = torch.cuda.current_stream(self.device)

        success = self.context.execute_async_v3(
            stream.cuda_stream
        )

        if not success:
            raise RuntimeError("TensorRT inference execution failed.")

        # NMS uses PyTorch operations, so synchronize before CPU transfer.
        stream.synchronize()

        # ---------------------------------------
        # 3. Non-Maximum Suppression
        # ---------------------------------------

        prediction = output_tensors[self.output_name].cpu()

        detections = non_max_suppression(
            prediction,
            self.conf_threshold,
            self.iou_threshold
        )[0]

        if len(detections) == 0:
            return []

        # ---------------------------------------
        # 4. Scale boxes to original image
        # ---------------------------------------

        detections[:, :4] = scale_boxes(
            input_tensor.shape[2:],
            detections[:, :4],
            original.shape
        ).round()

        # ---------------------------------------
        # 5. Format detection results
        # ---------------------------------------

        results = []

        for *xyxy, confidence, class_id in detections:

            x1, y1, x2, y2 = [
                int(v.item()) for v in xyxy
            ]

            results.append({
                "box": [
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1
                ],
                "confidence": float(confidence.item())
            })

        return results


# ==================================================
# GLOBAL DETECTOR
# ==================================================

class Detector1:

    def __init__(self, weights, gpu_id=0):
        self.detector = YOLODetector(weights, 0.5, gpu_id)

    def detect(self, image):

        detections = self.detector.predict(image)

        if not detections:
            return []

        best = max(
            detections,
            key=lambda item: item["confidence"]
        )

        return np.array(best["box"])


# ==================================================
# LOCAL TRACKING DETECTOR
# ==================================================

class Detector2:

    def __init__(self, weights, gpu_id=0):
        self.detector = YOLODetector(weights, 0.1, gpu_id)

    def detect(self, image, x_prev, y_prev):

        detections = self.detector.predict(image)

        selected = []

        for item in detections:

            x, y, w, h = item["box"]

            cx = x + w / 2
            cy = y + h / 2

            distance = np.sqrt(
                (cx - x_prev) ** 2 +
                (cy - y_prev) ** 2
            )

            if distance < 50:
                selected.append((item, distance))

        if not selected:
            return []

        best = max(
            selected,
            key=lambda pair: (
                pair[0]["confidence"],
                -pair[1]
            )
        )

        return np.array(best[0]["box"])


# ==================================================
# LOCAL INITIALIZATION DETECTOR
# ==================================================

class Detector3:

    def __init__(self, weights, gpu_id=0):
        self.detector = YOLODetector(weights, 0.5, gpu_id)

    def detect(self, image, x_prev, y_prev):

        detections = self.detector.predict(image)

        selected = []

        for item in detections:

            x, y, w, h = item["box"]

            cx = x + w / 2
            cy = y + h / 2

            distance = np.sqrt(
                (cx - x_prev) ** 2 +
                (cy - y_prev) ** 2
            )

            if distance < 10:
                selected.append((item, distance))

        if not selected:
            return []

        best = min(
            selected,
            key=lambda pair: pair[1]
        )

        return np.array(best[0]["box"])
