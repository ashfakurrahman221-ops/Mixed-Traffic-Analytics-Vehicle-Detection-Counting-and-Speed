"""
Multi-Object Tracking (MOT) Evaluator.
Computes standard CLEAR MOT metrics (MOTA, MOTP, IDSW, FP, FN, Frag)
and ID metrics (IDF1, IDP, IDR) based on IoU bipartite matching.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.metrics.detection import compute_box_matrix_iou, compute_iou


@dataclass
class TrackBox:
    """Bounding box with frame, ID, and coordinates."""

    frame: int
    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float = 1.0
    class_id: Optional[Union[int, str]] = None


@dataclass
class MOTResult:
    """Evaluation metrics for multi-object tracking."""

    mota: float
    motp: float
    idf1: float
    idp: float
    idr: float
    idsw: int
    tp: int
    fp: int
    fn: int
    total_gt: int
    total_pred: int
    frag: int = 0
    frame_count: int = 0

    def summary(self) -> Dict[str, Any]:
        return {
            "MOTA": round(self.mota, 4),
            "MOTP": round(self.motp, 4),
            "IDF1": round(self.idf1, 4),
            "IDP": round(self.idp, 4),
            "IDR": round(self.idr, 4),
            "IDSW": self.idsw,
            "TP": self.tp,
            "FP": self.fp,
            "FN": self.fn,
            "Total_GT": self.total_gt,
            "Total_Pred": self.total_pred,
            "Frag": self.frag,
            "Frames": self.frame_count,
        }


class MOTEvaluator:
    """
    Evaluator for multi-object tracking algorithms.
    Supports CLEAR MOT (MOTA, MOTP, IDSW) and ID metrics (IDF1, IDP, IDR).
    """

    def __init__(self, iou_threshold: float = 0.50) -> None:
        self.iou_threshold = iou_threshold

    @staticmethod
    def _to_track_boxes(
        data: Union[List[TrackBox], pd.DataFrame, List[Dict[str, Any]]],
    ) -> List[TrackBox]:
        """Convert varied input formats (DataFrame, dicts) to List[TrackBox]."""
        if isinstance(data, list):
            if not data:
                return []
            if isinstance(data[0], TrackBox):
                return data  # type: ignore
            # List of dicts
            result = []
            for item in data:
                bbox = item.get("bbox")
                if bbox is None:
                    # check x1, y1, x2, y2 or bb_left, bb_top, bb_width, bb_height
                    if "x1" in item:
                        bbox = (item["x1"], item["y1"], item["x2"], item["y2"])
                    elif "bb_left" in item:
                        bbox = (
                            item["bb_left"],
                            item["bb_top"],
                            item["bb_left"] + item["bb_width"],
                            item["bb_top"] + item["bb_height"],
                        )
                result.append(
                    TrackBox(
                        frame=int(item["frame"]),
                        track_id=int(item["id"] if "id" in item else item.get("track_id", 0)),
                        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        confidence=float(item.get("conf", item.get("confidence", 1.0))),
                        class_id=item.get("class_id"),
                    )
                )
            return result

        elif isinstance(data, pd.DataFrame):
            result = []
            cols = {c.lower(): c for c in data.columns}
            f_col = cols.get("frame")
            id_col = cols.get("track_id", cols.get("id"))

            has_x1 = "x1" in cols and "y1" in cols and "x2" in cols and "y2" in cols
            has_mot = "bb_left" in cols and "bb_top" in cols and "bb_width" in cols and "bb_height" in cols

            for _, row in data.iterrows():
                f_idx = int(row[f_col])
                t_id = int(row[id_col])

                if has_x1:
                    bbox = (row[cols["x1"]], row[cols["y1"]], row[cols["x2"]], row[cols["y2"]])
                elif has_mot:
                    l, t, w, h = (
                        row[cols["bb_left"]],
                        row[cols["bb_top"]],
                        row[cols["bb_width"]],
                        row[cols["bb_height"]],
                    )
                    bbox = (l, t, l + w, t + h)
                else:
                    raise ValueError("DataFrame must contain either (x1, y1, x2, y2) or (bb_left, bb_top, bb_width, bb_height)")

                conf = float(row[cols["conf"]]) if "conf" in cols else float(row[cols.get("confidence", 1.0)])
                result.append(
                    TrackBox(
                        frame=f_idx,
                        track_id=t_id,
                        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        confidence=conf,
                    )
                )
            return result

        raise TypeError(f"Unsupported data type for tracking evaluation: {type(data)}")

    def evaluate(
        self,
        ground_truth: Union[List[TrackBox], pd.DataFrame, List[Dict[str, Any]]],
        predictions: Union[List[TrackBox], pd.DataFrame, List[Dict[str, Any]]],
    ) -> MOTResult:
        """
        Evaluate tracking metrics between ground truth and tracker predictions.

        Returns:
            MOTResult containing MOTA, MOTP, IDF1, IDSW, FP, FN, etc.
        """
        gt_boxes = self._to_track_boxes(ground_truth)
        pred_boxes = self._to_track_boxes(predictions)

        # Group by frame
        gt_by_frame: Dict[int, List[TrackBox]] = collections.defaultdict(list)
        pred_by_frame: Dict[int, List[TrackBox]] = collections.defaultdict(list)

        for b in gt_boxes:
            gt_by_frame[b.frame].append(b)
        for b in pred_boxes:
            pred_by_frame[b.frame].append(b)

        all_frames = sorted(set(list(gt_by_frame.keys()) + list(pred_by_frame.keys())))

        total_gt = len(gt_boxes)
        total_pred = len(pred_boxes)

        if total_gt == 0:
            return MOTResult(
                mota=0.0 if total_pred > 0 else 1.0,
                motp=0.0,
                idf1=0.0 if total_pred > 0 else 1.0,
                idp=0.0,
                idr=0.0,
                idsw=0,
                tp=0,
                fp=total_pred,
                fn=0,
                total_gt=0,
                total_pred=total_pred,
                frame_count=len(all_frames),
            )

        # -------------------------------------------------------------
        # 1. Frame-by-frame Hungarian matching for CLEAR MOT & IDSW
        # -------------------------------------------------------------
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_idsw = 0
        iou_sum = 0.0

        # Mapping: gt_id -> last matched pred_id
        last_matched_tracker: Dict[int, int] = {}
        # Fragmentations tracking: gt_id -> (last_frame_seen, was_tracked)
        gt_tracking_state: Dict[int, Tuple[int, bool]] = {}
        frag_count = 0

        # Record pairwise overlaps for IDF1 global matching:
        # overlap_matrix[(gt_id, pred_id)] = count of frames matched with IoU >= threshold
        overlap_counts: Dict[Tuple[int, int], int] = collections.defaultdict(int)

        for f in all_frames:
            gts = gt_by_frame.get(f, [])
            preds = pred_by_frame.get(f, [])

            if len(gts) == 0:
                total_fp += len(preds)
                continue

            if len(preds) == 0:
                total_fn += len(gts)
                for g in gts:
                    if g.track_id in gt_tracking_state:
                        last_f, was_tracked = gt_tracking_state[g.track_id]
                        if was_tracked and (f == last_f + 1):
                            # Track lost
                            pass
                    gt_tracking_state[g.track_id] = (f, False)
                continue

            # Compute IoU cost matrix
            gt_arr = np.array([g.bbox for g in gts], dtype=np.float32)
            pred_arr = np.array([p.bbox for p in preds], dtype=np.float32)
            iou_mat = compute_box_matrix_iou(gt_arr, pred_arr)

            cost_mat = 1.0 - iou_mat
            row_ind, col_ind = linear_sum_assignment(cost_mat)

            matched_gt_indices = set()
            matched_pred_indices = set()

            for r, c in zip(row_ind, col_ind):
                if iou_mat[r, c] >= self.iou_threshold:
                    matched_gt_indices.add(r)
                    matched_pred_indices.add(c)
                    total_tp += 1
                    iou_sum += float(iou_mat[r, c])

                    gt_id = gts[r].track_id
                    pred_id = preds[c].track_id

                    overlap_counts[(gt_id, pred_id)] += 1

                    # Check ID Switch
                    if gt_id in last_matched_tracker:
                        if last_matched_tracker[gt_id] != pred_id:
                            total_idsw += 1
                    last_matched_tracker[gt_id] = pred_id

                    # Fragmentation check
                    if gt_id in gt_tracking_state:
                        last_f, was_tracked = gt_tracking_state[gt_id]
                        if not was_tracked:
                            # Was untracked in previous appearance, now recovered!
                            frag_count += 1
                    gt_tracking_state[gt_id] = (f, True)

            # Unmatched GTs -> False Negatives
            for r, g in enumerate(gts):
                if r not in matched_gt_indices:
                    total_fn += 1
                    gt_tracking_state[g.track_id] = (f, False)

            # Unmatched Preds -> False Positives
            total_fp += len(preds) - len(matched_pred_indices)

        # Compute MOTA & MOTP
        mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1.0, float(total_gt))
        motp = (iou_sum / total_tp) if total_tp > 0 else 0.0

        # -------------------------------------------------------------
        # 2. Global Bipartite Matching for IDF1
        # -------------------------------------------------------------
        unique_gt_ids = sorted(set(b.track_id for b in gt_boxes))
        unique_pred_ids = sorted(set(b.track_id for b in pred_boxes))

        if unique_gt_ids and unique_pred_ids:
            gt_id_map = {gid: i for i, gid in enumerate(unique_gt_ids)}
            pred_id_map = {pid: j for j, pid in enumerate(unique_pred_ids)}

            cost_grid = np.zeros((len(unique_gt_ids), len(unique_pred_ids)), dtype=np.float32)
            for (gid, pid), count in overlap_counts.items():
                if gid in gt_id_map and pid in pred_id_map:
                    cost_grid[gt_id_map[gid], pred_id_map[pid]] = count

            # Maximize overlap (minimize negative overlap)
            row_ind, col_ind = linear_sum_assignment(-cost_grid)
            idtp = float(np.sum(cost_grid[row_ind, col_ind]))
        else:
            idtp = 0.0

        idfp = total_pred - idtp
        idfn = total_gt - idtp

        idp = idtp / max(1.0, idtp + idfp)
        idr = idtp / max(1.0, idtp + idfn)
        idf1 = (2.0 * idtp) / max(1.0, 2.0 * idtp + idfp + idfn)

        return MOTResult(
            mota=float(mota),
            motp=float(motp),
            idf1=float(idf1),
            idp=float(idp),
            idr=float(idr),
            idsw=total_idsw,
            tp=total_tp,
            fp=total_fp,
            fn=total_fn,
            total_gt=total_gt,
            total_pred=total_pred,
            frag=frag_count,
            frame_count=len(all_frames),
        )
