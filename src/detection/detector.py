"""YOLO detector wrapper supporting Dhaka-AI 21 vehicle classes and mock fallback."""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

try:
    from src.vehicle_render import draw_vehicle_sprite
except Exception:
    draw_vehicle_sprite = None

# Standard Dhaka-AI 21 vehicle classes
DHAKA_AI_CLASSES = [
    "ambulance",
    "army vehicle",
    "auto rickshaw",
    "bicycle",
    "bus",
    "car",
    "garbage van",
    "human hauler",
    "minibus",
    "minivan",
    "motorbike",
    "pickup",
    "police car",
    "rickshaw",
    "scooter",
    "suv",
    "taxi",
    "three wheelers (cng)",
    "truck",
    "van",
    "wheelbarrow",
]

# Normalization mapping for variant spellings (hyphens vs spaces, case)
DHAKA_CLASS_NORMALIZE = {
    c.lower().replace("-", " ").replace("_", " "): c for c in DHAKA_AI_CLASSES
}

# Mapping from standard COCO classes to Dhaka-AI vehicle classes
COCO_TO_DHAKA_MAP = {
    1: "bicycle",
    2: "car",
    3: "motorbike",
    5: "bus",
    7: "truck",
}


@dataclass
class Detection:
    """Represents a single bounding box detection."""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def x1(self) -> float:
        return float(self.bbox[0])

    @property
    def y1(self) -> float:
        return float(self.bbox[1])

    @property
    def x2(self) -> float:
        return float(self.bbox[2])

    @property
    def y2(self) -> float:
        return float(self.bbox[3])

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        """Center of bounding box (cx, cy)."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Road-contact point (bottom-center) of vehicle."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def to_numpy(self) -> np.ndarray:
        """Return numpy array: [x1, y1, x2, y2, confidence, class_id]."""
        return np.array([self.x1, self.y1, self.x2, self.y2, self.confidence, float(self.class_id)], dtype=np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": [self.x1, self.y1, self.x2, self.y2],
            "confidence": float(self.confidence),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "center": list(self.center),
            "bottom_center": list(self.bottom_center),
        }


class YOLODetector:
    """YOLO detector wrapper supporting Ultralytics models and mock/fallback mode."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        classes: Optional[List[str]] = None,
        device: Optional[str] = None,
        mock: bool = False,
    ):
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes or DHAKA_AI_CLASSES
        self.device = device
        self.is_mock = mock

        self.model = None
        self._mock_frame_counter = 0
        self._preset_mock_detections: Optional[Dict[int, List[Detection]]] = None
        self._simulated_vehicles: List[Dict[str, Any]] = []

        if not self.is_mock:
            self._load_model()
        else:
            logger.info("YOLODetector running in explicit mock mode.")
            self._init_mock_simulation()

    def _load_model(self) -> None:
        """Attempt to load Ultralytics YOLO model; fallback to mock on failure."""
        if not self.weights_path or not os.path.exists(self.weights_path):
            logger.warning(
                "Weights file %s not found or not provided. Falling back to mock detector.",
                self.weights_path,
            )
            self.is_mock = True
            self._init_mock_simulation()
            return

        try:
            from ultralytics import YOLO  # type: ignore

            self.model = YOLO(self.weights_path)
            logger.info("Successfully loaded YOLO weights from %s", self.weights_path)
        except Exception as e:
            logger.warning(
                "Failed to load Ultralytics YOLO model (%s). Falling back to mock detector.",
                e,
            )
            self.is_mock = True
            self._init_mock_simulation()

    def _init_mock_simulation(self) -> None:
        """Initialize rich synthetic vehicle trajectories representing Dhaka mixed traffic."""
        def _get_cid(cname: str, fallback: int) -> int:
            return DHAKA_AI_CLASSES.index(cname) if cname in DHAKA_AI_CLASSES else fallback

        self._simulated_vehicles = [
            # Downstream lane (moving downwards, facing_down = True)
            {
                "id": 1,
                "class_name": "car",
                "class_id": _get_cid("car", 5),
                "start_pos": [380.0, 0.0],
                "size": [72.0, 115.0],
                "speed": [0.0, 7.5],
                "conf": 0.91,
            },
            {
                "id": 2,
                "class_name": "bus",
                "class_id": _get_cid("bus", 4),
                "start_pos": [500.0, 0.0],
                "size": [115.0, 190.0],
                "speed": [0.0, 5.0],
                "conf": 0.94,
            },
            {
                "id": 3,
                "class_name": "motorbike",
                "class_id": _get_cid("motorbike", 10),
                "start_pos": [440.0, 0.0],
                "size": [36.0, 58.0],
                "speed": [0.0, 10.0],
                "conf": 0.88,
            },
            {
                "id": 4,
                "class_name": "ambulance",
                "class_id": _get_cid("ambulance", 0),
                "start_pos": [380.0, 0.0],
                "size": [78.0, 125.0],
                "speed": [0.0, 9.0],
                "conf": 0.95,
            },
            {
                "id": 5,
                "class_name": "truck",
                "class_id": _get_cid("truck", 18),
                "start_pos": [260.0, 0.0],
                "size": [110.0, 185.0],
                "speed": [0.0, 5.2],
                "conf": 0.92,
            },
            {
                "id": 6,
                "class_name": "suv",
                "class_id": _get_cid("suv", 15),
                "start_pos": [490.0, 0.0],
                "size": [76.0, 120.0],
                "speed": [0.0, 8.0],
                "conf": 0.90,
            },
            {
                "id": 7,
                "class_name": "taxi",
                "class_id": _get_cid("taxi", 16),
                "start_pos": [380.0, 0.0],
                "size": [72.0, 114.0],
                "speed": [0.0, 7.8],
                "conf": 0.90,
            },
            {
                "id": 8,
                "class_name": "minibus",
                "class_id": _get_cid("minibus", 8),
                "start_pos": [500.0, 0.0],
                "size": [95.0, 155.0],
                "speed": [0.0, 5.8],
                "conf": 0.89,
            },
            {
                "id": 9,
                "class_name": "minivan",
                "class_id": _get_cid("minivan", 9),
                "start_pos": [370.0, 0.0],
                "size": [74.0, 122.0],
                "speed": [0.0, 7.2],
                "conf": 0.87,
            },
            {
                "id": 10,
                "class_name": "army vehicle",
                "class_id": _get_cid("army_vehicle", 1),
                "start_pos": [260.0, 0.0],
                "size": [112.0, 180.0],
                "speed": [0.0, 5.0],
                "conf": 0.93,
            },
            {
                "id": 11,
                "class_name": "garbagevan",
                "class_id": _get_cid("garbagevan", 6),
                "start_pos": [260.0, 0.0],
                "size": [92.0, 150.0],
                "speed": [0.0, 4.8],
                "conf": 0.85,
            },

            # Upstream lane (moving upwards, facing_down = False)
            {
                "id": 12,
                "class_name": "auto rickshaw",
                "class_id": _get_cid("auto_rickshaw", 2),
                "start_pos": [740.0, 0.0],
                "size": [65.0, 85.0],
                "speed": [0.0, -6.5],
                "conf": 0.87,
            },
            {
                "id": 13,
                "class_name": "rickshaw",
                "class_id": _get_cid("rickshaw", 13),
                "start_pos": [980.0, 0.0],
                "size": [55.0, 80.0],
                "speed": [0.0, -4.2],
                "conf": 0.85,
            },
            {
                "id": 14,
                "class_name": "human hauler",
                "class_id": _get_cid("human_hauler", 7),
                "start_pos": [860.0, 0.0],
                "size": [78.0, 130.0],
                "speed": [0.0, -6.8],
                "conf": 0.89,
            },
            {
                "id": 15,
                "class_name": "policecar",
                "class_id": _get_cid("policecar", 12),
                "start_pos": [730.0, 0.0],
                "size": [74.0, 118.0],
                "speed": [0.0, -8.5],
                "conf": 0.93,
            },
            {
                "id": 16,
                "class_name": "pickup",
                "class_id": _get_cid("pickup", 11),
                "start_pos": [860.0, 0.0],
                "size": [75.0, 125.0],
                "speed": [0.0, -6.2],
                "conf": 0.88,
            },
            {
                "id": 17,
                "class_name": "bicycle",
                "class_id": _get_cid("bicycle", 3),
                "start_pos": [1010.0, 0.0],
                "size": [32.0, 52.0],
                "speed": [0.0, -3.8],
                "conf": 0.84,
            },
            {
                "id": 18,
                "class_name": "scooter",
                "class_id": _get_cid("scooter", 14),
                "start_pos": [740.0, 0.0],
                "size": [34.0, 56.0],
                "speed": [0.0, -7.5],
                "conf": 0.86,
            },
            {
                "id": 19,
                "class_name": "three wheelers",
                "class_id": _get_cid("three_wheelers", 17),
                "start_pos": [860.0, 0.0],
                "size": [68.0, 95.0],
                "speed": [0.0, -5.5],
                "conf": 0.86,
            },
            {
                "id": 20,
                "class_name": "van",
                "class_id": _get_cid("van", 19),
                "start_pos": [860.0, 0.0],
                "size": [75.0, 124.0],
                "speed": [0.0, -6.0],
                "conf": 0.87,
            },
            {
                "id": 21,
                "class_name": "wheelbarrow",
                "class_id": _get_cid("wheelbarrow", 20),
                "start_pos": [1030.0, 0.0],
                "size": [45.0, 70.0],
                "speed": [0.0, -2.5],
                "conf": 0.82,
            },
        ]

    def set_mock_detections(self, detections_by_frame: Dict[int, List[Detection]]) -> None:
        """Inject predetermined mock detections for testing."""
        self._preset_mock_detections = detections_by_frame

    def reset_mock(self) -> None:
        """Reset mock simulation frame counter."""
        self._mock_frame_counter = 0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run object detection on an image frame.

        Args:
            frame: BGR numpy image array.

        Returns:
            List of Detection objects.
        """
        if self.is_mock or self.model is None:
            return self._mock_detect(frame)

        return self._real_detect(frame)

    def detect_raw(self, frame: np.ndarray) -> np.ndarray:
        """Run detection and return numpy array shape (N, 6): [x1, y1, x2, y2, score, class_id].

        Compatible with standard ByteTrack / SORT tracking input.
        """
        detections = self.detect(frame)
        if not detections:
            return np.empty((0, 6), dtype=np.float32)
        return np.vstack([d.to_numpy() for d in detections])

    def _real_detect(self, frame: np.ndarray) -> List[Detection]:
        """Perform inference using Ultralytics YOLO model."""
        h, w = frame.shape[:2]
        kwargs: Dict[str, Any] = {
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model(frame, **kwargs)
        detections: List[Detection] = []

        if not results:
            return detections

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        names_dict = result.names if hasattr(result, "names") else {}

        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls_idx = int(box.cls[0].cpu().numpy())

            raw_name = names_dict.get(cls_idx, str(cls_idx)).lower()

            # Handle COCO class mapping if standard pretrained YOLO is used
            if cls_idx in COCO_TO_DHAKA_MAP:
                class_name = COCO_TO_DHAKA_MAP[cls_idx]
            else:
                norm_name = raw_name.replace("-", " ").replace("_", " ")
                class_name = DHAKA_CLASS_NORMALIZE.get(norm_name, raw_name)

            # Map class_name to standard class_id in DHAKA_AI_CLASSES if present
            if class_name in DHAKA_AI_CLASSES:
                target_cls_id = DHAKA_AI_CLASSES.index(class_name)
            else:
                target_cls_id = cls_idx

            # Filter if specific classes were requested
            if self.classes and class_name not in self.classes and raw_name not in self.classes:
                continue

            x1 = max(0.0, min(float(xyxy[0]), float(w)))
            y1 = max(0.0, min(float(xyxy[1]), float(h)))
            x2 = max(0.0, min(float(xyxy[2]), float(w)))
            y2 = max(0.0, min(float(xyxy[3]), float(h)))

            if x2 > x1 and y2 > y1:
                detections.append(
                    Detection(
                        bbox=[x1, y1, x2, y2],
                        confidence=conf,
                        class_id=target_cls_id,
                        class_name=class_name,
                    )
                )

        return detections

    def _mock_detect(self, frame: np.ndarray) -> List[Detection]:
        """Generate simulated detections for offline testing and pipeline verification."""
        frame_idx = self._mock_frame_counter
        self._mock_frame_counter += 1

        # Check for preset mock detections first
        if self._preset_mock_detections is not None:
            return self._preset_mock_detections.get(frame_idx, [])

        h, w = frame.shape[:2] if frame is not None and frame.size > 0 else (720, 1280)
        detections: List[Detection] = []

        cycle_len = 4200.0
        num_v = len(self._simulated_vehicles)

        for idx, veh in enumerate(self._simulated_vehicles):
            start_x, _ = veh["start_pos"]
            bw, bh = veh["size"]
            dx, dy = veh["speed"]
            facing_down = (dy >= 0)

            # Stagger departures evenly across cycle to avoid crowded pile-ups (3-5 vehicles at a time)
            slot_offset = idx * (cycle_len / max(1, num_v))
            step_speed = abs(dy) if abs(dy) > 0.1 else 6.0
            pos = (slot_offset + step_speed * frame_idx) % cycle_len

            if facing_down:
                curr_y = pos - bh
            else:
                curr_y = h - (pos - bh)

            # Only process if currently visible on road
            if -bh < curr_y < (h + 30):
                curr_x = start_x
                # Realistic perspective slight widening along road lanes
                lane_drift = (curr_y / float(h)) * (35 if curr_x > (w / 2) else -35)
                curr_x += lane_drift

                x1 = max(0.0, min(curr_x, float(w - 1)))
                y1 = max(0.0, min(curr_y, float(h - 1)))
                x2 = max(0.0, min(curr_x + bw, float(w)))
                y2 = max(0.0, min(curr_y + bh, float(h)))

                if (x2 - x1) > 10 and (y2 - y1) > 10:
                    if frame is not None and frame.size > 0 and draw_vehicle_sprite is not None:
                        try:
                            draw_vehicle_sprite(frame, [x1, y1, x2, y2], str(veh["class_name"]), dy=float(dy))
                        except Exception:
                            pass

                    detections.append(
                        Detection(
                            bbox=[x1, y1, x2, y2],
                            confidence=float(veh["conf"]),
                            class_id=int(veh["class_id"]),
                            class_name=str(veh["class_name"]),
                        )
                    )

        return detections
