"""
ByteTrack Multi-Object Tracker implementation.
Features 2-stage association (high/low confidence), Kalman filter motion prediction,
ignore-region filtering, and majority-vote class stabilization.
"""

from typing import List, Optional, Tuple, Union
import numpy as np

from .kalman_filter import KalmanFilter
from .matching import iou_distance, linear_assignment
from .track import BaseTrack, STrack, TrackState
from .ignore_region import IgnoreRegionFilter


class BYTETracker:
    """ByteTrack tracker for real-time multi-object tracking in video streams."""

    def __init__(
        self,
        track_thresh: float = 0.5,
        low_thresh: float = 0.1,
        match_thresh: float = 0.8,
        second_match_thresh: float = 0.5,
        unconfirmed_match_thresh: float = 0.7,
        track_buffer: int = 30,
        frame_rate: int = 30,
        min_box_area: float = 10.0,
        ignore_region_filter: Optional[IgnoreRegionFilter] = None,
        stabilizer_window: int = 15,
    ) -> None:
        """
        Args:
            track_thresh: High-confidence detection threshold for primary association.
            low_thresh: Low-confidence detection threshold for secondary association.
            match_thresh: Maximum cost (1 - IoU) for primary match.
            second_match_thresh: Maximum cost (1 - IoU) for secondary match.
            unconfirmed_match_thresh: Maximum cost (1 - IoU) for unconfirmed tracks.
            track_buffer: Number of lost frames before track removal.
            frame_rate: Video frame rate.
            min_box_area: Minimum bounding box area in pixels to track.
            ignore_region_filter: Optional IgnoreRegionFilter instance.
            stabilizer_window: Sliding window size for class label stabilization.
        """
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.second_match_thresh = second_match_thresh
        self.unconfirmed_match_thresh = unconfirmed_match_thresh
        self.frame_rate = frame_rate
        self.track_buffer = track_buffer
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)
        self.min_box_area = min_box_area
        self.ignore_region_filter = ignore_region_filter
        self.stabilizer_window = stabilizer_window

        self.kalman_filter = KalmanFilter()
        self.tracked_tracks: List[STrack] = []
        self.lost_tracks: List[STrack] = []
        self.removed_tracks: List[STrack] = []
        self.frame_id = 0

    def reset(self) -> None:
        """Reset tracker state and track IDs."""
        self.tracked_tracks.clear()
        self.lost_tracks.clear()
        self.removed_tracks.clear()
        self.frame_id = 0
        BaseTrack.reset_id()

    def update(
        self,
        detections: Union[np.ndarray, List[List[float]]],
        img_info: Optional[Tuple[int, int]] = None,
    ) -> List[STrack]:
        """Update tracks with detections from the current video frame.

        Args:
            detections: Array of detections of shape (N, 5) or (N, 6):
                        [x1, y1, x2, y2, score] or [x1, y1, x2, y2, score, class_id]
            img_info: Optional tuple (height, width) of the current frame.

        Returns:
            activated_tracks: List of currently tracked STrack objects.
        """
        self.frame_id += 1
        activated_tracks: List[STrack] = []
        refind_tracks: List[STrack] = []
        lost_tracks: List[STrack] = []
        removed_tracks: List[STrack] = []

        det_arr = np.asarray(detections, dtype=np.float32)
        if det_arr.size == 0 or det_arr.ndim == 1:
            det_arr = np.empty((0, 6), dtype=np.float32)
        elif det_arr.shape[1] == 5:
            # Append default class 0 if class_id is missing
            default_cls = np.zeros((det_arr.shape[0], 1), dtype=np.float32)
            det_arr = np.hstack([det_arr, default_cls])

        # 1. Ignore-region filtering
        if self.ignore_region_filter is not None and len(det_arr) > 0:
            det_arr = self.ignore_region_filter.filter_detections(det_arr, point_mode="bottom_center")

        # 2. Area filtering
        if len(det_arr) > 0:
            areas = (det_arr[:, 2] - det_arr[:, 0]) * (det_arr[:, 3] - det_arr[:, 1])
            valid_area = areas >= self.min_box_area
            det_arr = det_arr[valid_area]

        # 3. Partition into high and low confidence detections
        scores = det_arr[:, 4] if len(det_arr) > 0 else np.array([])
        high_mask = scores >= self.track_thresh
        low_mask = (scores >= self.low_thresh) & (scores < self.track_thresh)

        dets_high = det_arr[high_mask] if len(det_arr) > 0 else np.empty((0, 6))
        dets_low = det_arr[low_mask] if len(det_arr) > 0 else np.empty((0, 6))

        # Convert to STrack detection objects
        detections_high: List[STrack] = []
        for det in dets_high:
            tlbr = det[:4]
            tlwh = STrack.tlbr_to_tlwh(tlbr)
            detections_high.append(
                STrack(tlwh, score=det[4], class_id=int(det[5]), stabilizer_window=self.stabilizer_window)
            )

        detections_low: List[STrack] = []
        for det in dets_low:
            tlbr = det[:4]
            tlwh = STrack.tlbr_to_tlwh(tlbr)
            detections_low.append(
                STrack(tlwh, score=det[4], class_id=int(det[5]), stabilizer_window=self.stabilizer_window)
            )

        # Separate confirmed tracked tracks from unconfirmed
        unconfirmed: List[STrack] = []
        tracked_stracks: List[STrack] = []
        for track in self.tracked_tracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # Step 1: Predict current locations of existing tracks with Kalman filter
        strack_pool = self._joint_tracks(tracked_stracks, self.lost_tracks)
        for track in strack_pool:
            track.predict()

        # Step 2: Associate high-confidence detections with track pool
        dists = iou_distance(strack_pool, detections_high)
        matches, u_track, u_detection = linear_assignment(dists, thresh=self.match_thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections_high[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_tracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_tracks.append(track)

        # Step 3: Associate low-confidence detections with remaining tracked tracks
        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]
        dists_second = iou_distance(r_tracked_stracks, detections_low)
        matches_sec, u_track_sec, _ = linear_assignment(dists_second, thresh=self.second_match_thresh)

        for itracked, idet in matches_sec:
            track = r_tracked_stracks[itracked]
            det = detections_low[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_tracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_tracks.append(track)

        for it in u_track_sec:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_tracks.append(track)

        # Step 4: Associate unconfirmed tracks with remaining high-confidence detections
        detections_remaining = [detections_high[i] for i in u_detection]
        dists_unconf = iou_distance(unconfirmed, detections_remaining)
        matches_unconf, u_unconfirmed, u_det_final = linear_assignment(
            dists_unconf, thresh=self.unconfirmed_match_thresh
        )

        for itracked, idet in matches_unconf:
            unconfirmed[itracked].update(detections_remaining[idet], self.frame_id)
            activated_tracks.append(unconfirmed[itracked])

        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_tracks.append(track)

        # Step 5: Initialize new tracks for unmatched high-confidence detections
        for inew in u_det_final:
            track = detections_remaining[inew]
            if track.score >= self.track_thresh:
                track.activate(self.kalman_filter, self.frame_id)
                activated_tracks.append(track)

        # Step 6: Update lost tracks and remove expired ones
        for track in self.lost_tracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed_tracks.append(track)

        # Update internal track collections
        self.tracked_tracks = [t for t in self.tracked_tracks if t.state == TrackState.Tracked]
        self.tracked_tracks = self._joint_tracks(self.tracked_tracks, activated_tracks)
        self.tracked_tracks = self._joint_tracks(self.tracked_tracks, refind_tracks)
        self.lost_tracks = self._sub_tracks(self.lost_tracks, self.tracked_tracks)
        self.lost_tracks.extend(lost_tracks)
        self.lost_tracks = self._sub_tracks(self.lost_tracks, self.removed_tracks)
        self.removed_tracks.extend(removed_tracks)

        # Deduplicate active tracks
        self.tracked_tracks, self.lost_tracks = self._remove_duplicate_tracks(
            self.tracked_tracks, self.lost_tracks
        )

        # Return active tracks
        output_stracks = [track for track in self.tracked_tracks if track.is_activated]
        return output_stracks

    @staticmethod
    def _joint_tracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
        """Combine two track lists avoiding duplicate track IDs."""
        seen = set()
        res = []
        for t in tlista:
            if t.track_id not in seen:
                seen.add(t.track_id)
                res.append(t)
        for t in tlistb:
            if t.track_id not in seen:
                seen.add(t.track_id)
                res.append(t)
        return res

    @staticmethod
    def _sub_tracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
        """Remove tracks from tlista that exist in tlistb."""
        sub_ids = {t.track_id for t in tlistb}
        return [t for t in tlista if t.track_id not in sub_ids]

    @staticmethod
    def _remove_duplicate_tracks(
        stracksa: List[STrack], stracksb: List[STrack]
    ) -> Tuple[List[STrack], List[STrack]]:
        """Remove redundant overlapping tracks between two sets."""
        pdist = iou_distance(stracksa, stracksb)
        pairs = np.where(pdist < 0.15)
        dupa, dupb = list(), list()
        for p, q in zip(*pairs):
            timep = stracksa[p].frame_id - stracksa[p].start_frame
            timeq = stracksb[q].frame_id - stracksb[q].start_frame
            if timep > timeq:
                dupb.append(q)
            else:
                dupa.append(p)
        resa = [t for i, t in enumerate(stracksa) if i not in dupa]
        resb = [t for i, t in enumerate(stracksb) if i not in dupb]
        return resa, resb
