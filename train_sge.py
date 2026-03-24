import argparse
import os
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from pycocotools.coco import COCO
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from seio.models.sge_model import SGEBaselineModel, build_spatial_relations, converse_relations
from seio.utils import get_rank, is_main_process, reduce_tensor, save_ckpt, seed_everything, to_device


class SGECocoStuffDataset(Dataset):
    """COCO-Stuff graph dataset for the SGE baseline only."""

    def __init__(
        self,
        root: str,
        image_dir: str,
        instances_json: str,
        stuff_json: str,
        min_objects: int,
        max_objects: int,
        min_object_area: float,
        subset_ids_txt: str,
        use_stuff: bool,
        max_nodes: int,
        object_mask_token_id: int,
        relation_mask_token_id: int,
    ) -> None:
        self.root = root
        self.image_dir = os.path.join(root, image_dir)
        self.min_objects = min_objects
        self.max_objects = max_objects
        self.min_object_area = min_object_area
        self.subset_ids_txt = subset_ids_txt
        self.use_stuff = use_stuff
        self.max_nodes = max_nodes
        self.object_mask_token_id = object_mask_token_id
        self.relation_mask_token_id = relation_mask_token_id

        self.coco_inst = COCO(os.path.join(root, instances_json))
        self.coco_stuff = COCO(os.path.join(root, stuff_json)) if use_stuff and stuff_json else None
        self.allowed_ids = self._load_subset_ids()
        self.category_id_map = self._build_category_id_map()
        self.ids = self._build_valid_ids()

    def _load_subset_ids(self) -> Optional[Set[int]]:
        if not self.subset_ids_txt:
            return None

        subset_path = os.path.join(self.root, self.subset_ids_txt)
        if not os.path.exists(subset_path):
            raise FileNotFoundError(f"Missing subset id file: {subset_path}")

        with open(subset_path, "r", encoding="utf-8") as handle:
            return {int(line.strip()) for line in handle if line.strip()}

    def _annotation_area_ratio(self, ann: Dict, width: int, height: int) -> float:
        image_area = float(max(width * height, 1))
        if "area" in ann and ann["area"] is not None:
            return float(ann["area"]) / image_area
        if "bbox" not in ann:
            return 0.0
        _, _, bw, bh = ann["bbox"]
        return float(max(bw, 0.0) * max(bh, 0.0)) / image_area

    def _build_category_id_map(self) -> Dict[int, int]:
        category_records = {}
        for cat in self.coco_inst.loadCats(self.coco_inst.getCatIds()):
            category_records[int(cat["id"])] = cat
        if self.coco_stuff is not None:
            for cat in self.coco_stuff.loadCats(self.coco_stuff.getCatIds()):
                name = str(cat.get("name", "")).strip().lower()
                if int(cat["id"]) == 183 or name in {"other", "unlabeled"}:
                    continue
                category_records[int(cat["id"])] = cat
        return {cat_id: idx for idx, cat_id in enumerate(sorted(category_records.keys()))}

    def _clip_bbox(self, bbox: List[float], width: int, height: int) -> Tuple[float, float, float, float]:
        x, y, bw, bh = bbox
        x1 = np.clip(x, 0, width - 1)
        y1 = np.clip(y, 0, height - 1)
        x2 = np.clip(x + bw, x1 + 1, width)
        y2 = np.clip(y + bh, y1 + 1, height)
        return x1 / width, y1 / height, x2 / width, y2 / height

    def _filter_annotations(self, anns: List[Dict], meta: Dict) -> List[Dict]:
        filtered = []
        for ann in anns:
            if "bbox" not in ann:
                continue
            if self._annotation_area_ratio(ann, meta["width"], meta["height"]) < self.min_object_area:
                continue
            if int(ann["category_id"]) not in self.category_id_map:
                continue
            filtered.append(ann)
        return filtered

    def _load_filtered_layout_annotations(self, img_id: int, meta: Dict) -> List[Dict]:
        anns = self._filter_annotations(
            self.coco_inst.loadAnns(self.coco_inst.getAnnIds(imgIds=[img_id], iscrowd=False)),
            meta,
        )
        if self.coco_stuff is not None:
            anns.extend(
                self._filter_annotations(
                    self.coco_stuff.loadAnns(self.coco_stuff.getAnnIds(imgIds=[img_id])),
                    meta,
                )
            )
        return anns

    def _load_filtered_object_annotations(self, img_id: int, meta: Dict) -> List[Dict]:
        return self._filter_annotations(
            self.coco_inst.loadAnns(self.coco_inst.getAnnIds(imgIds=[img_id], iscrowd=False)),
            meta,
        )

    def _load_graph_annotations(self, img_id: int, meta: Dict) -> List[Dict]:
        anns = list(self._load_filtered_layout_annotations(img_id, meta))
        anns.sort(key=lambda ann: float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])), reverse=True)
        anns = anns[: self.max_nodes]
        anns.sort(
            key=lambda ann: (
                ann["bbox"][0] + 0.5 * ann["bbox"][2],
                ann["bbox"][1] + 0.5 * ann["bbox"][3],
            )
        )
        return anns

    def _build_valid_ids(self) -> List[int]:
        image_ids = self.coco_inst.getImgIds()
        if self.allowed_ids is not None:
            image_ids = [img_id for img_id in image_ids if img_id in self.allowed_ids]

        valid_ids = []
        for img_id in image_ids:
            meta = self.coco_inst.loadImgs([img_id])[0]
            image_path = os.path.join(self.image_dir, meta["file_name"])
            if not os.path.exists(image_path):
                continue
            object_anns = self._load_filtered_object_annotations(img_id, meta)
            if self.min_objects <= len(object_anns) <= self.max_objects:
                valid_ids.append(img_id)
        return valid_ids

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_id = self.ids[idx]
        meta = self.coco_inst.loadImgs([img_id])[0]
        anns = self._load_graph_annotations(img_id, meta)

        boxes = [self._clip_bbox(ann["bbox"], meta["width"], meta["height"]) for ann in anns]
        classes = [self.category_id_map[int(ann["category_id"])] for ann in anns]
        boxes_t = torch.tensor(boxes, dtype=torch.float32)  # [N, 4]
        object_target_ids = torch.tensor(classes, dtype=torch.long)  # [N]
        object_valid = torch.ones(len(anns), dtype=torch.float32)  # [N]

        relation_target_ids = build_spatial_relations(boxes_t, object_valid)  # [N, N]
        relation_valid = torch.ones(len(anns), len(anns), dtype=torch.float32)  # [N, N]
        relation_valid.fill_diagonal_(0.0)
        converse_target_ids = converse_relations(relation_target_ids)  # [N, N]

        masked_index = random.randrange(len(anns))
        object_input_ids = object_target_ids.clone()  # [N]
        object_input_ids[masked_index] = self.object_mask_token_id
        object_mask = torch.zeros(len(anns), dtype=torch.float32)  # [N]
        object_mask[masked_index] = 1.0

        relation_input_ids = relation_target_ids.clone()  # [N, N]
        relation_mask = torch.zeros(len(anns), len(anns), dtype=torch.float32)  # [N, N]
        relation_mask[masked_index, :] = relation_valid[masked_index, :]
        relation_mask[:, masked_index] = torch.maximum(relation_mask[:, masked_index], relation_valid[:, masked_index])
        relation_mask.fill_diagonal_(0.0)
        relation_input_ids[relation_mask > 0.5] = self.relation_mask_token_id

        return {
            "image_id": torch.tensor(img_id, dtype=torch.long),
            "object_input_ids": object_input_ids,
            "object_target_ids": object_target_ids,
            "object_valid": object_valid,
            "object_mask": object_mask,
            "relation_input_ids": relation_input_ids,
            "relation_target_ids": relation_target_ids,
            "relation_valid": relation_valid,
            "relation_mask": relation_mask,
            "converse_target_ids": converse_target_ids,
        }


def collate_sge(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    max_nodes = max(item["object_input_ids"].shape[0] for item in batch)
    out: Dict[str, torch.Tensor] = {
        "image_id": torch.stack([item["image_id"] for item in batch], dim=0),
    }

    def pad_1d(key: str, pad_value: int | float, dtype: torch.dtype) -> torch.Tensor:
        padded = []
        for item in batch:
            value = item[key].to(dtype)
            if value.shape[0] < max_nodes:
                pad = torch.full((max_nodes - value.shape[0],), pad_value, dtype=dtype)
                value = torch.cat([value, pad], dim=0)
            padded.append(value)
        return torch.stack(padded, dim=0)

    def pad_2d(key: str, pad_value: int | float, dtype: torch.dtype) -> torch.Tensor:
        padded = []
        for item in batch:
            value = item[key].to(dtype)
            if value.shape[0] < max_nodes:
                pad_rows = max_nodes - value.shape[0]
                pad = torch.full((pad_rows, value.shape[1]), pad_value, dtype=dtype)
                value = torch.cat([value, pad], dim=0)
            if value.shape[1] < max_nodes:
                pad_cols = max_nodes - value.shape[1]
                pad = torch.full((value.shape[0], pad_cols), pad_value, dtype=dtype)
                value = torch.cat([value, pad], dim=1)
            padded.append(value)
        return torch.stack(padded, dim=0)

    out["object_input_ids"] = pad_1d("object_input_ids", 0, torch.long)  # [B, N]
    out["object_target_ids"] = pad_1d("object_target_ids", 0, torch.long)  # [B, N]
    out["object_valid"] = pad_1d("object_valid", 0.0, torch.float32)  # [B, N]
    out["object_mask"] = pad_1d("object_mask", 0.0, torch.float32)  # [B, N]
    out["relation_input_ids"] = pad_2d("relation_input_ids", 0, torch.long)  # [B, N, N]
    out["relation_target_ids"] = pad_2d("relation_target_ids", 0, torch.long)  # [B, N, N]
    out["relation_valid"] = pad_2d("relation_valid", 0.0, torch.float32)  # [B, N, N]
    out["relation_mask"] = pad_2d("relation_mask", 0.0, torch.float32)  # [B, N, N]
    out["converse_target_ids"] = pad_2d("converse_target_ids", 0, torch.long)  # [B, N, N]
    return out


def check_dataset_root(cfg) -> str:
    root = os.path.abspath(cfg.dataset.root)
    if not os.path.isdir(root):
        raise SystemExit(f"Set dataset.root to a valid COCO-Stuff directory. Current value: {cfg.dataset.root}")

    required = [
        os.path.join(root, cfg.dataset.instances_json),
        os.path.join(root, cfg.dataset.image_dir),
    ]
    if cfg.dataset.use_stuff:
        required.append(os.path.join(root, cfg.dataset.stuff_json))
    if cfg.dataset.get("subset_ids", ""):
        required.append(os.path.join(root, cfg.dataset.subset_ids))

    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        raise SystemExit("Missing dataset files:\n" + "\n".join(missing))
    return root


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        if not torch.cuda.is_available():
            raise SystemExit("Multi-GPU training requires CUDA. Launch train_sge.py with torchrun on GPU nodes.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device.index)

    return distributed, local_rank, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def resolve_local_batch_size(global_batch_size: int, distributed: bool) -> int:
    if not distributed:
        return global_batch_size

    world_size = dist.get_world_size()
    if global_batch_size < world_size or global_batch_size % world_size != 0:
        raise SystemExit(
            f"train.batch_size must be divisible by WORLD_SIZE for DDP. "
            f"Got batch_size={global_batch_size}, WORLD_SIZE={world_size}."
        )
    return global_batch_size // world_size


def build_dataloader(cfg, distributed: bool):
    train_set = SGECocoStuffDataset(
        root=cfg.dataset.root,
        image_dir=cfg.dataset.image_dir,
        instances_json=cfg.dataset.instances_json,
        stuff_json=cfg.dataset.stuff_json,
        min_objects=cfg.dataset.min_objects,
        max_objects=cfg.dataset.max_objects,
        min_object_area=cfg.dataset.min_object_area,
        subset_ids_txt=cfg.dataset.get("subset_ids", ""),
        use_stuff=cfg.dataset.use_stuff,
        max_nodes=cfg.dataset.max_nodes,
        object_mask_token_id=cfg.model.num_object_classes,
        relation_mask_token_id=cfg.model.num_relation_classes,
    )
    sampler = (
        DistributedSampler(
            train_set,
            num_replicas=dist.get_world_size(),
            rank=get_rank(),
            shuffle=True,
            seed=cfg.seed,
            drop_last=True,
        )
        if distributed
        else None
    )
    loader = DataLoader(
        train_set,
        batch_size=resolve_local_batch_size(cfg.train.batch_size, distributed),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_sge,
    )
    return loader, sampler


def maybe_resume(model, optimizer, scaler, resume_path: str | None) -> int:
    if not resume_path:
        return 0

    ckpt = torch.load(resume_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["opt_g"])
    if ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt.get("epoch", 0))


def build_optimizer(cfg, model: torch.nn.Module) -> torch.optim.Optimizer:
    opt_name = str(cfg.train.optimizer).lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.wd)
    return torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.wd)


def build_log_postfix(losses: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {
        "total": float(reduce_tensor(losses["total"]).item()),
        "sge": float(reduce_tensor(losses["l_sge"]).item()),
        "sym": float(reduce_tensor(losses["l_sym"]).item()),
        "conv": float(reduce_tensor(losses["l_conv"]).item()),
        "obj_acc": float(reduce_tensor(losses["obj_acc"]).item()),
        "rel_acc": float(reduce_tensor(losses["rel_acc"]).item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config_sge_coco_stuff.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    distributed, local_rank, device = setup_distributed()

    try:
        cfg = OmegaConf.load(args.config)
        cfg.dataset.root = check_dataset_root(cfg)
        seed_everything(cfg.seed + get_rank())
        os.makedirs(cfg.output_dir, exist_ok=True)

        loader, sampler = build_dataloader(cfg, distributed)
        if is_main_process():
            print(f"Filtered SGE training samples: {len(loader.dataset)}")

        model = SGEBaselineModel(
            num_object_classes=cfg.model.num_object_classes,
            num_relation_classes=cfg.model.num_relation_classes,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
        ).to(device)
        optimizer = build_optimizer(cfg, model)
        scaler = GradScaler(enabled=bool(cfg.train.amp and device.type == "cuda"))
        start_epoch = maybe_resume(model, optimizer, scaler, args.resume)

        if distributed:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
            if is_main_process():
                print(
                    f"DDP enabled on {dist.get_world_size()} GPUs. "
                    f"Per-rank batch size: {resolve_local_batch_size(cfg.train.batch_size, True)}. "
                    f"Global batch size: {cfg.train.batch_size}."
                )
        if start_epoch > 0 and is_main_process():
            print(f"Resuming from epoch {start_epoch}.")

        for epoch in range(start_epoch, cfg.train.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

            model.train()
            pbar = tqdm(loader, desc=f"epoch {epoch + 1}", disable=not is_main_process())
            for step, batch in enumerate(pbar):
                batch = to_device(batch, device)
                with autocast(enabled=scaler.is_enabled()):
                    out = model(batch)
                    losses = model.module.compute_losses(batch, out, cfg.loss.lambda_sym, cfg.loss.lambda_conv) if hasattr(model, "module") else model.compute_losses(batch, out, cfg.loss.lambda_sym, cfg.loss.lambda_conv)
                    total_loss = losses["total"]

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(total_loss).backward()
                if cfg.train.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                if step % cfg.train.log_interval == 0 and is_main_process():
                    pbar.set_postfix(**build_log_postfix(losses))

            if (epoch + 1) % cfg.train.save_interval == 0 and is_main_process():
                save_ckpt(
                    os.path.join(cfg.output_dir, f"epoch_{epoch + 1}.pt"),
                    model,
                    optimizer,
                    None,
                    epoch + 1,
                    scaler=scaler,
                )
            if distributed:
                dist.barrier()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
