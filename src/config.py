"""
Configuration schemas and loaders for traffic video analytics pipeline.
Provides Pydantic models for type safety, validation, and serialization.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# Standard Dhaka-AI 21 vehicle classes
DHAKA_AI_CLASSES: List[str] = [
    "ambulance",
    "army_vehicle",
    "auto_rickshaw",
    "bicycle",
    "bus",
    "car",
    "garbagevan",
    "human_hauler",
    "minibus",
    "minivan",
    "motorbike",
    "pickup",
    "policecar",
    "rickshaw",
    "scooter",
    "suv",
    "taxi",
    "three_wheelers",
    "truck",
    "van",
    "wheelbarrow",
]

# Standard UA-DETRAC vehicle classes
UA_DETRAC_CLASSES: List[str] = [
    "car",
    "bus",
    "van",
    "others",
]


class ConfigBase(BaseModel):
    """Base model supporting dictionary-like item access."""

    class Config:
        arbitrary_types_allowed = True
        extra = "allow"

    def __getitem__(self, item: str) -> Any:
        try:
            return getattr(self, item)
        except AttributeError:
            raise KeyError(f"Key '{item}' not found in {self.__class__.__name__}")

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item)

    def get(self, item: str, default: Any = None) -> Any:
        return getattr(self, item, default)


class DetectorConfig(ConfigBase):
    """Configuration for vehicle object detection."""

    model_path: str = Field(default="yolov8n.pt", description="Path to YOLO weights or model file")
    confidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Detection confidence threshold")
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0, description="NMS IoU threshold")
    device: str = Field(default="cpu", description="Execution device: 'cpu' or 'cuda'")
    input_size: int = Field(default=640, gt=0, description="Inference input image size (e.g. 640)")
    classes: Optional[List[str]] = Field(default=None, description="Allowed class names filter")
    mock_mode: bool = Field(default=False, description="Fallback / mock mode when weights are unavailable")

    @field_validator("confidence_threshold", "iou_threshold")
    @classmethod
    def check_thresholds(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {v}")
        return v


class TrackerConfig(ConfigBase):
    """Configuration for multi-object tracking (ByteTrack / SORT)."""

    tracker_type: str = Field(default="bytetrack", description="'bytetrack' or 'sort'")
    track_thresh: float = Field(default=0.45, ge=0.0, le=1.0, description="Detection score to initialize/keep track")
    high_thresh: float = Field(default=0.6, ge=0.0, le=1.0, description="First-association score threshold")
    match_thresh: float = Field(default=0.7, ge=0.0, le=1.0, description="IoU matching threshold")
    track_buffer: int = Field(default=30, ge=1, description="Frames to keep lost track alive")
    min_box_area: float = Field(default=100.0, ge=0.0, description="Minimum box area in pixels to track")
    frame_rate: int = Field(default=30, ge=1, description="Video frame rate for Kalman prediction")
    majority_vote_window: int = Field(default=15, ge=1, description="Window size for class majority vote stabilization")

    @field_validator("tracker_type")
    @classmethod
    def validate_tracker_type(cls, v: str) -> str:
        valid = {"bytetrack", "sort"}
        if v.lower() not in valid:
            raise ValueError(f"tracker_type must be one of {valid}, got '{v}'")
        return v.lower()


class CountingLine(ConfigBase):
    """Virtual counting line specification."""

    id: str = Field(..., description="Unique line identifier (e.g. 'line_inbound')")
    name: str = Field(default="", description="Descriptive line name")
    points: List[Tuple[int, int]] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Line segment endpoints [[x1, y1], [x2, y2]]",
    )
    direction: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Expected traversal normal / direction vector [dx, dy]",
    )
    allowed_classes: Optional[List[str]] = Field(
        default=None,
        description="Filter vehicles counted by class name",
    )

    @field_validator("points")
    @classmethod
    def validate_points(cls, pts: List[Any]) -> List[Tuple[int, int]]:
        if len(pts) != 2:
            raise ValueError(f"CountingLine points must have exactly 2 coordinates, got {len(pts)}")
        p1 = (int(pts[0][0]), int(pts[0][1]))
        p2 = (int(pts[1][0]), int(pts[1][1]))
        if p1 == p2:
            raise ValueError("CountingLine endpoints cannot be identical")
        return [p1, p2]


class SpeedCalibrationConfig(ConfigBase):
    """Road-plane homography calibration and speed estimation settings."""

    enabled: bool = Field(default=True, description="Enable speed estimation")
    fps: float = Field(default=30.0, gt=0.0, description="Video frames per second")
    src_points: Optional[List[Tuple[float, float]]] = Field(
        default=None,
        description="4 quad pixel coordinates on road plane [[x, y], ...]",
    )
    dst_points: Optional[List[Tuple[float, float]]] = Field(
        default=None,
        description="4 real-world metric coordinates in meters [[x, y], ...]",
    )
    homography_matrix: Optional[List[List[float]]] = Field(
        default=None,
        description="Precomputed 3x3 homography matrix (image -> metric)",
    )
    min_track_length: int = Field(default=5, ge=2, description="Min tracking frames before reporting speed")
    smoothing_window: int = Field(default=5, ge=1, description="Moving average / Kalman smoothing window")
    max_speed_kmh: float = Field(default=200.0, gt=0.0, description="Speed outlier clamp threshold")

    @model_validator(mode="after")
    def validate_calibration(self) -> SpeedCalibrationConfig:
        if self.enabled:
            has_pts = self.src_points is not None and self.dst_points is not None
            has_mat = self.homography_matrix is not None
            if has_pts:
                if len(self.src_points) != 4 or len(self.dst_points) != 4:
                    raise ValueError("src_points and dst_points must each contain exactly 4 points")
            elif not has_mat:
                # Allowed to be unfilled before interactive calibration
                pass
        return self


class VisualizerConfig(ConfigBase):
    """Settings for output frame annotation and video generation."""

    draw_boxes: bool = Field(default=True, description="Draw vehicle bounding boxes")
    draw_ids: bool = Field(default=True, description="Draw tracker track IDs")
    draw_labels: bool = Field(default=True, description="Draw vehicle class labels")
    draw_speeds: bool = Field(default=True, description="Draw vehicle speed in km/h")
    draw_trails: bool = Field(default=True, description="Draw motion trajectory trails")
    draw_lines: bool = Field(default=True, description="Draw virtual counting lines")
    draw_dashboard: bool = Field(default=True, description="Draw summary counts dashboard")
    trail_length: int = Field(default=30, ge=1, description="Number of past positions to draw in trail")
    font_scale: float = Field(default=0.6, gt=0.0, description="OpenCV font scale")
    thickness: int = Field(default=2, ge=1, description="Drawing line/box thickness")


class BaselineConfig(ConfigBase):
    """Configuration for MOG2 background subtractor baseline."""

    history: int = Field(default=500, ge=1, description="MOG2 history")
    var_threshold: float = Field(default=25.0, gt=0.0, description="MOG2 Mahalanobis distance threshold")
    detect_shadows: bool = Field(default=True, description="Shadow detection in MOG2")
    min_contour_area: float = Field(default=400.0, ge=1.0, description="Minimum blob area in pixels")
    morph_kernel_size: int = Field(default=5, ge=1, description="Morphological opening/closing kernel size")


class PipelineConfig(ConfigBase):
    """Root configuration for traffic monitoring and analytics pipeline."""

    input_video: str = Field(default="data/test_video.mp4", description="Path to input video file or RTSP stream")
    output_video: Optional[str] = Field(default=None, description="Path to save annotated video (optional)")
    output_dir: str = Field(default="output", description="Directory to store logs, CSVs, and plots")
    export_csv: bool = Field(default=True, description="Export vehicle tracking logs to CSV")
    export_charts: bool = Field(default=True, description="Generate and export per-minute count charts")
    device: str = Field(default="cpu", description="Global compute device ('cpu' or 'cuda')")
    
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    counting_lines: List[CountingLine] = Field(default_factory=list)
    ignore_polygons: List[List[Tuple[int, int]]] = Field(
        default_factory=list,
        description="Polygons to ignore detections (e.g. sidewalks, sky)",
    )
    speed_calibration: SpeedCalibrationConfig = Field(default_factory=SpeedCalibrationConfig)
    visualizer: VisualizerConfig = Field(default_factory=VisualizerConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)


def load_config(config_path: Union[str, Path]) -> PipelineConfig:
    """
    Load pipeline configuration from a YAML file.
    
    Args:
        config_path: Path to YAML config file.
        
    Returns:
        PipelineConfig instance validated against schema.
        
    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If YAML parsing or validation fails.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_dict = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML from {path}: {exc}") from exc

    if not isinstance(raw_dict, dict):
        raise ValueError(f"Expected dictionary in config YAML, got {type(raw_dict).__name__}")

    return PipelineConfig(**raw_dict)


def save_config(config: Union[PipelineConfig, Dict[str, Any]], output_path: Union[str, Path]) -> None:
    """
    Save pipeline configuration to a YAML file.
    
    Args:
        config: PipelineConfig instance or dict.
        output_path: Target path to write YAML.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(config, BaseModel):
        data = config.model_dump(mode="json")
    elif isinstance(config, dict):
        data = config
    else:
        raise TypeError(f"Expected PipelineConfig or dict, got {type(config).__name__}")

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def get_default_config() -> PipelineConfig:
    """Create and return a default PipelineConfig with sensible defaults."""
    cfg = PipelineConfig()
    cfg.counting_lines = [
        CountingLine(
            id="line_main_in",
            name="Inbound Traffic",
            points=[(100, 300), (500, 300)],
            direction=(0.0, 1.0),
        )
    ]
    return cfg
