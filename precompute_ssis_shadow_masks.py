import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[2]
    seio_root = Path(__file__).resolve().parents[1]
    default_ssis_root = workspace_root / "shadow-detection" / "SSIS-main"
    default_data_root = workspace_root / "seio-repro" / "seio" / "data"
    default_cfg = default_ssis_root / "configs" / "SSIS" / "MS_R_101_BiFPN_SSISv2_demo.yaml"
    default_weights = seio_root / "model_ssisv2_final.pth"

    parser = argparse.ArgumentParser(description="Precompute SSIS shadow masks for COCO-Stuff images.")
    parser.add_argument("--ssis-root", type=Path, default=default_ssis_root)
    parser.add_argument("--dataset-root", type=Path, default=default_data_root)
    parser.add_argument("--image-dirs", nargs="+", default=["train2017", "val2017"])
    parser.add_argument("--output-dir", type=Path, default=default_data_root / "shadow_masks" / "ssisv2")
    parser.add_argument("--config-file", type=Path, default=default_cfg)
    parser.add_argument("--weights", type=Path, default=default_weights)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--predict-threshold", type=float, default=0.1)
    parser.add_argument("--shadow-class-id", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def add_ssis_to_path(ssis_root: Path) -> None:
    ssis_root = ssis_root.resolve()
    if not ssis_root.exists():
        raise FileNotFoundError(f"SSIS root not found: {ssis_root}")
    if str(ssis_root) not in sys.path:
        sys.path.insert(0, str(ssis_root))


def build_predictor(args: argparse.Namespace):
    from adet.config import get_cfg
    from detectron2.engine.defaults import DefaultPredictor
    from detectron2.utils.logger import setup_logger

    setup_logger()

    cfg = get_cfg()
    cfg.merge_from_file(str(args.config_file))
    cfg.MODEL.WEIGHTS = str(args.weights)
    cfg.MODEL.DEVICE = args.device
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = args.predict_threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.predict_threshold
    cfg.MODEL.FCOS.INFERENCE_TH_TEST = args.predict_threshold
    cfg.MODEL.MEInst.INFERENCE_TH_TEST = args.predict_threshold
    cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = args.predict_threshold
    cfg.freeze()
    return DefaultPredictor(cfg)


def unwrap_predictions(result) -> Dict:
    if isinstance(result, dict):
        return result
    if isinstance(result, (list, tuple)):
        if not result:
            return {}
        first = result[0]
        if isinstance(first, dict):
            return first
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], dict):
            return first[0]
    raise TypeError(f"Unsupported prediction output type: {type(result)!r}")


def instances_to_shadow_union(instances, shadow_class_id: int, threshold: float, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if instances is None or not instances.has("pred_masks"):
        return mask

    instances = instances.to("cpu")
    pred_masks = instances.pred_masks
    pred_classes = instances.pred_classes
    scores = instances.scores if instances.has("scores") else None

    if hasattr(pred_masks, "numpy"):
        pred_masks = pred_masks.numpy()
    else:
        pred_masks = np.asarray(pred_masks)

    if hasattr(pred_classes, "numpy"):
        pred_classes = pred_classes.numpy()
    else:
        pred_classes = np.asarray(pred_classes)

    if scores is None:
        scores = np.ones((pred_masks.shape[0],), dtype=np.float32)
    elif hasattr(scores, "numpy"):
        scores = scores.numpy()
    else:
        scores = np.asarray(scores)

    keep = (pred_classes == shadow_class_id) & (scores >= threshold)
    if not np.any(keep):
        return mask

    shadow_union = np.any(pred_masks[keep].astype(bool), axis=0)
    return (shadow_union.astype(np.uint8) * 255)


def iter_image_paths(dataset_root: Path, image_dirs: Iterable[str], max_images: int) -> List[Path]:
    image_paths: List[Path] = []
    for image_dir in image_dirs:
        cur_dir = dataset_root / image_dir
        if not cur_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {cur_dir}")
        image_paths.extend(sorted([p for p in cur_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]))

    if max_images > 0:
        image_paths = image_paths[:max_images]
    return image_paths


def main() -> None:
    args = parse_args()
    add_ssis_to_path(args.ssis_root)
    if not args.weights.exists():
        raise FileNotFoundError(
            f"Missing SSIS weights: {args.weights}\n"
            "Download the pretrained checkpoint into shadow-detection/SSIS-main/tools/output/... first."
        )
    predictor = build_predictor(args)

    image_paths = iter_image_paths(args.dataset_root, args.image_dirs, args.max_images)
    if not image_paths:
        raise SystemExit("No images found.")

    failures = 0
    for image_path in tqdm(image_paths, desc="precompute ssis masks"):
        rel_parent = image_path.parent.name
        out_dir = args.output_dir / rel_parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{image_path.stem}.png"
        if out_path.exists() and not args.overwrite:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        try:
            predictions = unwrap_predictions(predictor(image))
            instances = predictions.get("instances")
            shadow_union = instances_to_shadow_union(
                instances=instances,
                shadow_class_id=args.shadow_class_id,
                threshold=args.predict_threshold,
                height=image.shape[0],
                width=image.shape[1],
            )
        except Exception as exc:
            failures += 1
            if args.fail_fast:
                raise
            print(f"[warn] failed on {image_path}: {exc}")
            shadow_union = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        if not cv2.imwrite(str(out_path), shadow_union):
            raise RuntimeError(f"Failed to write mask: {out_path}")

    if failures > 0:
        print(f"[warn] completed with {failures} failed images written as empty masks")


if __name__ == "__main__":
    main()
