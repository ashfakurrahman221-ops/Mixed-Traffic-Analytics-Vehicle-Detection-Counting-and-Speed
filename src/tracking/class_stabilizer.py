"""
Majority-vote class stabilizer for multi-object tracking.
Prevents rapid label flickering on tracked objects across consecutive video frames.
"""

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple


class MajorityVoteClassStabilizer:
    """Stabilizes the semantic class label of a track using windowed or cumulative majority voting."""

    def __init__(self, window_size: int = 15, use_confidence_weights: bool = True) -> None:
        """
        Args:
            window_size: Maximum number of recent observations to retain for voting.
            use_confidence_weights: Whether to weight votes by detection confidence score.
        """
        self.window_size = window_size
        self.use_confidence_weights = use_confidence_weights
        self.history: List[Tuple[int, float]] = []  # List of (class_id, score)

    def update(self, class_id: int, confidence: float = 1.0) -> int:
        """Record a new class observation and return the current stabilized class ID.

        Args:
            class_id: Detected class identifier.
            confidence: Detection confidence score (0.0 to 1.0).

        Returns:
            stabilized_class_id: The stabilized class ID after majority voting.
        """
        self.history.append((int(class_id), float(confidence)))
        if len(self.history) > self.window_size:
            self.history.pop(0)

        return self.get_stabilized_class()

    def get_stabilized_class(self) -> int:
        """Get the current stabilized class ID based on accumulated history.

        Returns:
            The winning class ID. If history is empty, returns -1.
        """
        if not self.history:
            return -1

        if self.use_confidence_weights:
            scores_by_class: Dict[int, float] = defaultdict(float)
            for cls_id, score in self.history:
                scores_by_class[cls_id] += max(0.01, score)

            # Return class with highest weighted score
            # In case of tie, prefer the latest observation
            best_class = self.history[-1][0]
            best_score = -1.0
            for cls_id, score in scores_by_class.items():
                if score > best_score:
                    best_score = score
                    best_class = cls_id
            return best_class
        else:
            # Simple majority voting
            classes = [cls_id for cls_id, _ in self.history]
            counter = Counter(classes)
            # Most common returns list of (element, count) sorted by count descending
            most_common = counter.most_common()
            max_count = most_common[0][1]
            # If tie, fallback to latest observation
            candidates = [c for c, count in most_common if count == max_count]
            if len(candidates) == 1:
                return candidates[0]
            # Break tie with the latest observed class among candidates
            for cls_id, _ in reversed(self.history):
                if cls_id in candidates:
                    return cls_id
            return candidates[0]

    def get_vote_distribution(self) -> Dict[int, float]:
        """Return the normalized vote or score distribution across classes."""
        if not self.history:
            return {}

        counts: Dict[int, float] = defaultdict(float)
        total = 0.0
        for cls_id, score in self.history:
            weight = score if self.use_confidence_weights else 1.0
            counts[cls_id] += weight
            total += weight

        if total <= 0:
            return {}
        return {k: v / total for k, v in counts.items()}

    def reset(self) -> None:
        """Clear observation history."""
        self.history.clear()
