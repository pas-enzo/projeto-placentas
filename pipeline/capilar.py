from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from .config import PipelineConfig
from .types import CropMasks, InstanceResult


def _masks_from_sahi(
    result, w: int, h: int, cls_keep: int
) -> tuple[CropMasks, list[float], list[float], int]:
    """Instance crops, confidences, per-instance areas (px) and union area (px)."""
    masks = CropMasks((h, w))
    confs: list[float] = []
    areas_px: list[float] = []
    union = np.zeros((h, w), dtype=bool)
    for op in result.object_prediction_list:
        if int(op.category.id) != cls_keep:
            continue
        if op.mask is None:
            continue
        m = op.mask.bool_mask
        if m.shape[0] != h or m.shape[1] != w:
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        areas_px.append(float(masks.append(m)))
        y0, x0, crop = masks.crop(len(masks) - 1)
        union[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] |= crop > 0
        score = getattr(op, "score", None)
        confs.append(float(score.value) if score is not None else 1.0)
    return masks, confs, areas_px, int(union.sum())


def _model_name(ckpt: Path) -> str:
    """Display name from the checkpoint path, e.g. .../capilar_yolo11n_fold_principal.pt -> 'YOLO11n-seg + SAHI'."""
    m = re.search(r"yolo(v?\d+[nsmlxc])", str(ckpt).lower())
    return f"YOLO{m.group(1)}-seg + SAHI" if m else "YOLO-seg + SAHI"


class CapilarModel:
    """YOLO-seg (YOLO11n by default) + SAHI sliced inference on native FOV."""

    def __init__(self, cfg: PipelineConfig | None = None, device: str | None = None):
        from sahi import AutoDetectionModel

        self.cfg = cfg or PipelineConfig()
        ckpt = self.cfg.capilar_ckpt_path
        if not ckpt.is_file():
            raise FileNotFoundError(f"Capillary checkpoint not found: {ckpt}")

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.det = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=str(ckpt),
            confidence_threshold=float(self.cfg.capilar_conf),
            device=self.device,
            image_size=int(self.cfg.capilar_imgsz),
            task="segment",
        )

    def predict_path(
        self,
        path: Path,
        conf: float | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> InstanceResult:
        """`on_progress(slices_done, slices_total)` is called by SAHI after each slice."""
        from sahi.predict import get_sliced_prediction

        from .viz import read_bgr

        conf = float(self.cfg.capilar_conf if conf is None else conf)
        self.det.confidence_threshold = conf

        bgr = read_bgr(path)
        h, w = bgr.shape[:2]
        result = get_sliced_prediction(
            str(path),
            self.det,
            slice_height=int(self.cfg.capilar_slice_h),
            slice_width=int(self.cfg.capilar_slice_w),
            overlap_height_ratio=float(self.cfg.capilar_overlap),
            overlap_width_ratio=float(self.cfg.capilar_overlap),
            perform_standard_pred=False,
            postprocess_type=str(self.cfg.capilar_postprocess),
            postprocess_match_metric=str(self.cfg.capilar_match_metric),
            postprocess_match_threshold=float(self.cfg.capilar_match_threshold),
            exclude_classes_by_id=[1],
            verbose=0,
            progress_callback=on_progress,
        )
        masks, confs, areas_px, union_px = _masks_from_sahi(
            result, w, h, cls_keep=int(self.cfg.capilar_cls_id)
        )
        factor = float(self.cfg.capilar_area_um2_per_px2)
        return InstanceResult(
            count=len(masks),
            area_px=float(sum(areas_px)),
            area_um2=float(sum(areas_px)) * factor,
            masks=masks,
            confidences=confs,
            model_name=_model_name(self.cfg.capilar_ckpt_path),
            areas_um2=[a * factor for a in areas_px],
            area_union_px=float(union_px),
            area_union_um2=union_px * factor,
        )

    def predict_bgr(
        self,
        bgr: np.ndarray,
        conf: float | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> InstanceResult:
        """Write a temp PNG and run SAHI (API expects a path)."""
        import tempfile

        with tempfile.NamedTemporaryFile(
            suffix=".png", delete=False, dir=self.cfg.tmp_dir_path
        ) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cv2.imwrite(str(tmp_path), bgr)
            return self.predict_path(tmp_path, conf=conf, on_progress=on_progress)
        finally:
            tmp_path.unlink(missing_ok=True)
