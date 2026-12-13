"""
Virtual counting line crossing detector.
Supports segment intersection, direction vector verification, strict anti-double-counting,
and per-class aggregation for traffic flow analytics.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np


@dataclass
class CrossingEvent:
    """Record of a single vehicle crossing event across a virtual line."""
    track_id: int
    frame_id: int
    class_id: int
    direction: str
    crossing_point: Tuple[float, float]
    speed_kmh: Optional[float] = None
    timestamp: Optional[float] = None


def _ccw(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Calculate 2D cross product of vector AB and AC."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
) -> bool:
    """Check if line segment (p1, p2) intersects with segment (p3, p4)."""
    d1 = _ccw(p3, p4, p1)
    d2 = _ccw(p3, p4, p2)
    d3 = _ccw(p1, p2, p3)
    d4 = _ccw(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True

    # Collinear boundary checks
    def on_segment(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        return (
            min(a[0], b[0]) - 1e-5 <= p[0] <= max(a[0], b[0]) + 1e-5 and
            min(a[1], b[1]) - 1e-5 <= p[1] <= max(a[1], b[1]) + 1e-5
        )

    if abs(d1) < 1e-6 and on_segment(p1, p3, p4):
        return True
    if abs(d2) < 1e-6 and on_segment(p2, p3, p4):
        return True
    if abs(d3) < 1e-6 and on_segment(p3, p1, p2):
        return True
    if abs(d4) < 1e-6 and on_segment(p4, p1, p2):
        return True

    return False


class CountingLine:
    """A virtual counting line that detects object trajectory crossings with direction validation
    and strict anti-double-counting prevention.
    """

    def __init__(
        self,
        line_id: str,
        pt1: Tuple[float, float],
        pt2: Tuple[float, float],
        direction_names: Tuple[str, str] = ("incoming", "outgoing"),
        allowed_direction: Optional[str] = None,
        once_per_track: bool = True,
    ) -> None:
        """
        Args:
            line_id: Identifier name for the counting line (e.g. 'lane_1', 'main_screen').
            pt1: Starting point (x, y) of the virtual line.
            pt2: Ending point (x, y) of the virtual line.
            direction_names: Tuple of (direction_pos, direction_neg) labels based on cross product sign.
            allowed_direction: If specified ('incoming', 'outgoing', etc.), counts only crossings matching this direction.
            once_per_track: If True, guarantees a track is counted at most once by this line.
        """
        self.line_id = str(line_id)
        self.pt1 = (float(pt1[0]), float(pt1[1]))
        self.pt2 = (float(pt2[0]), float(pt2[1]))
        self.direction_names = direction_names
        self.allowed_direction = allowed_direction
        self.once_per_track = once_per_track

        # State storage
        self.counted_track_ids: Set[int] = set()
        self.crossing_events: List[CrossingEvent] = []
        self.counts_by_class: Dict[int, int] = {}
        self.counts_by_direction: Dict[str, Dict[int, int]] = {
            direction_names[0]: {},
            direction_names[1]: {},
        }
        self.total_count = 0

    def reset(self) -> None:
        """Reset all counters and tracked states."""
        self.counted_track_ids.clear()
        self.crossing_events.clear()
        self.counts_by_class.clear()
        self.counts_by_direction = {
            self.direction_names[0]: {},
            self.direction_names[1]: {},
        }
        self.total_count = 0

    def compute_direction(
        self, prev_pt: Tuple[float, float], curr_pt: Tuple[float, float]
    ) -> str:
        """Determine movement direction relative to the counting line vector (pt1 -> pt2).

        Args:
            prev_pt: Previous position (x, y).
            curr_pt: Current position (x, y).

        Returns:
            direction_name: One of self.direction_names.
        """
        # Vector along counting line: L = pt2 - pt1
        lx = self.pt2[0] - self.pt1[0]
        ly = self.pt2[1] - self.pt1[1]

        # Movement vector: M = curr_pt - prev_pt
        mx = curr_pt[0] - prev_pt[0]
        my = curr_pt[1] - prev_pt[1]

        # 2D cross product: L x M = lx * my - ly * mx
        cross = lx * my - ly * mx
        return self.direction_names[0] if cross >= 0 else self.direction_names[1]

    def check_crossing(
        self,
        track_id: int,
        prev_point: Tuple[float, float],
        curr_point: Tuple[float, float],
        class_id: int = 0,
        frame_id: int = 0,
        speed_kmh: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> Optional[CrossingEvent]:
        """Test if a track's trajectory step crosses this line.

        Args:
            track_id: Unique integer track ID.
            prev_point: Previous track position (x, y).
            curr_point: Current track position (x, y).
            class_id: Object class index.
            frame_id: Current video frame index.
            speed_kmh: Estimated speed in km/h if available.
            timestamp: Video timestamp in seconds if available.

        Returns:
            CrossingEvent if a valid crossing occurred, None otherwise.
        """
        # Anti-double-counting check
        if self.once_per_track and track_id in self.counted_track_ids:
            return None

        # Check line segment intersection
        if not segments_intersect(self.pt1, self.pt2, prev_point, curr_point):
            return None

        # Determine crossing direction
        direction = self.compute_direction(prev_point, curr_point)

        # Direction filter check
        if self.allowed_direction is not None and direction != self.allowed_direction:
            return None

        # Record crossing
        self.counted_track_ids.add(track_id)
        self.total_count += 1
        self.counts_by_class[class_id] = self.counts_by_class.get(class_id, 0) + 1

        if direction not in self.counts_by_direction:
            self.counts_by_direction[direction] = {}
        self.counts_by_direction[direction][class_id] = (
            self.counts_by_direction[direction].get(class_id, 0) + 1
        )

        event = CrossingEvent(
            track_id=track_id,
            frame_id=frame_id,
            class_id=class_id,
            direction=direction,
            crossing_point=curr_point,
            speed_kmh=speed_kmh,
            timestamp=timestamp,
        )
        self.crossing_events.append(event)
        return event

    def update_tracks(
        self,
        tracks: list,
        frame_id: int = 0,
        speed_dict: Optional[Dict[int, float]] = None,
        timestamp: Optional[float] = None,
        point_extractor=None,
    ) -> List[CrossingEvent]:
        """Batch update with active tracks for the current frame.

        Args:
            tracks: List of active track objects (e.g. STrack).
            frame_id: Frame number.
            speed_dict: Optional mapping from track_id to speed_kmh.
            timestamp: Video timestamp in seconds.
            point_extractor: Callable to extract (x, y) from a track. Defaults to track.bottom_center.

        Returns:
            new_events: List of new CrossingEvent objects created in this frame.
        """
        new_events: List[CrossingEvent] = []

        for track in tracks:
            # Need at least 2 points in trajectory history
            if len(track.history) < 2:
                continue

            prev_pt = track.history[-2]
            curr_pt = track.history[-1]

            speed = speed_dict.get(track.track_id) if speed_dict else None
            cls_id = getattr(track, "class_id", 0)

            event = self.check_crossing(
                track_id=track.track_id,
                prev_point=prev_pt,
                curr_point=curr_pt,
                class_id=cls_id,
                frame_id=frame_id,
                speed_kmh=speed,
                timestamp=timestamp,
            )
            if event is not None:
                new_events.append(event)

        return new_events
