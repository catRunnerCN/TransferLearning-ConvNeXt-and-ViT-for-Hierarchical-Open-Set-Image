import os
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, get_worker_info
from torchvision import transforms

from utils.utils import load_class_mappings


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _is_valid_image_path(xigua_path: Path) -> bool:
    if xigua_path.suffix.lower() not in IMAGE_EXTENSIONS:
        return False
    for part in xigua_path.parts:
        if part.startswith("__MACOSX") or part.startswith("."):
            return False
    if xigua_path.name.startswith("._"):
        return False
    return True


class HierarchicalImageDataset(Dataset):

    def __init__(
        self,
        data_root: os.PathLike,
        mode: str = "train",
        transform: Optional[transforms.Compose] = None,
        train_csv: str = "train_data.csv",
        train_images: str = "train_images",
        test_images: Optional[str] = "test_images",
        superclass_mapping: str = "superclass_mapping.csv",
        subclass_mapping: str = "subclass_mapping.csv",
    ) -> None:
        self.ben_di_mulu = Path(data_root)
        self.zuoyong_mode = mode
        if transform is not None:
            self.tuqi_transformer = transform
        else:
            if self.zuoyong_mode == "train":
                self.tuqi_transformer = transforms.Compose(
                    [
                        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                        transforms.RandomHorizontalFlip(),
                        transforms.ColorJitter(
                            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
                        ),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225],
                        ),
                    ]
                )
            else:
                self.tuqi_transformer = transforms.Compose(
                    [
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225],
                        ),
                    ]
                )

        hunhe_mapping = load_class_mappings(
            self.ben_di_mulu / superclass_mapping, self.ben_di_mulu / subclass_mapping
        )
        self.super_id_to_name = hunhe_mapping["super"]["id_to_name"]
        self.sub_id_to_name = hunhe_mapping["sub"]["id_to_name"]

        self.super_name_to_id = hunhe_mapping["super"]["name_to_id"]
        self.sub_name_to_id = hunhe_mapping["sub"]["name_to_id"]

        self.num_super_classes = len(self.super_id_to_name)
        self.num_sub_classes = len(self.sub_id_to_name)

        self.train_csv = self.ben_di_mulu / train_csv
        self.peixun_yuan = self._resolve_zhaopian_yuandian(train_images)
        self.ceshi_yuan = (
            self._resolve_zhaopian_yuandian(test_images) if test_images else None
        )
        self.zhaopian_yuandian = self.peixun_yuan if mode == "train" else self.ceshi_yuan
        if self.zhaopian_yuandian is None:
            self.zhaopian_yuandian = self.peixun_yuan or {"type": "dir", "path": self.ben_di_mulu}

        self.cangchu_leixing = self.zhaopian_yuandian["type"]
        self.zhaopian_suo = self.zhaopian_yuandian["path"]
        self.wanming_map: Dict[str, Path] = {}
        self.xiangdui_map: Dict[str, Path] = {}
        if self.cangchu_leixing == "dir":
            (
                self.wanming_map,
                self.xiangdui_map,
            ) = self._build_directory_lookups(self.zhaopian_suo)
        self._zip_file: Optional[zipfile.ZipFile] = None
        self._worker_zips: Dict[int, zipfile.ZipFile] = {}

        self.records = self._load_records()
        self.super_to_subclasses = self._build_super_to_subclass()

    def _resolve_zhaopian_yuandian(self, relative_path: Optional[str]) -> Optional[Dict[str, object]]:
        if relative_path is None:
            return None
        lal_path = Path(relative_path)
        if not lal_path.is_absolute():
            lal_path = (self.ben_di_mulu / relative_path).resolve()
        if lal_path.is_dir():
            return {"type": "dir", "path": lal_path}
        if lal_path.is_file() and lal_path.suffix.lower() == ".zip":
            return {"type": "zip", "path": lal_path}
        if lal_path.suffix.lower() == ".zip":
            alt_dir = lal_path.with_suffix("")
            if alt_dir.is_dir():
                return {"type": "dir", "path": alt_dir}
        else:
            alt_zip = Path(str(lal_path) + ".zip")
            if alt_zip.is_file():
                return {"type": "zip", "path": alt_zip}
        default_kind = "zip" if lal_path.suffix.lower() == ".zip" else "dir"
        return {"type": default_kind, "path": lal_path}

    def _load_records(self) -> List[Dict[str, str]]:
        if self.zuoyong_mode == "train":
            laji_df = pd.read_csv(self.train_csv)
            return laji_df.to_dict(orient="records")
        return self._list_inference_images()

    def _list_inference_images(self) -> List[Dict[str, str]]:
        tubiao_list: List[Dict[str, str]] = []
        if self.cangchu_leixing == "dir":
            for rel_path in sorted(self.xiangdui_map.keys()):
                tubiao_list.append({"image": rel_path, "image_id": Path(rel_path).name})
        else:
            with zipfile.ZipFile(self.zhaopian_suo) as zf:
                for raw_name in zf.namelist():
                    candidate = Path(raw_name)
                    if _is_valid_image_path(candidate):
                        tubiao_list.append({"image": raw_name, "image_id": candidate.name})
        tubiao_list.sort(key=lambda x: x["image"])
        return tubiao_list

    def _build_super_to_subclass(self) -> Dict[int, List[int]]:
        hunhe_mapping: Dict[int, List[int]] = {}
        if self.zuoyong_mode != "train":
            return hunhe_mapping
        for benji_record in self.records:
            sid = int(benji_record["superclass_index"])
            sub = int(benji_record["subclass_index"])
            hunhe_mapping.setdefault(sid, set()).add(sub)
        return {k: sorted(v) for k, v in hunhe_mapping.items()}

    def get_subclass_splits(self) -> Dict[int, List[int]]:
        return self.super_to_subclasses

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        cuicu_record = self.records[idx]
        image_tensor = self._load_image(cuicu_record["image"])
        if self.zuoyong_mode == "train":
            super_id = torch.tensor(int(cuicu_record["superclass_index"]), dtype=torch.long)
            sub_id = torch.tensor(int(cuicu_record["subclass_index"]), dtype=torch.long)
            return image_tensor, super_id, sub_id
        return image_tensor, cuicu_record.get("image_id", cuicu_record["image"])

    def _load_image(self, image_name: str) -> torch.Tensor:
        if self.cangchu_leixing == "dir":
            lua_name = image_name.replace("\\", "/")
            candidate = (self.zhaopian_suo / lua_name).resolve()
            if not candidate.is_file():
                candidate = self.xiangdui_map.get(lua_name)
            if candidate is None:
                chou_basename = Path(image_name).name
                candidate = self.wanming_map.get(chou_basename)
            if candidate is None or not Path(candidate).is_file():
                fallback_paths = list(self.xiangdui_map.values())
                candidate = fallback_paths[0] if fallback_paths else self.zhaopian_suo
            with Image.open(candidate) as img:
                image = img.convert("RGB")
        else:
            image = Image.new("RGB", (224, 224))
        if self.tuqi_transformer:
            image = self.tuqi_transformer(image)
        return image

    def close(self) -> None:
        if self.cangchu_leixing == "zip":
            if self._zip_file is not None:
                self._zip_file.close()
            for la_zip in self._worker_zips.values():
                la_zip.close()
            self._worker_zips.clear()

    def __del__(self) -> None:
        self.close()

    def _build_directory_lookups(
        self, silly_root: Path
    ) -> Tuple[Dict[str, Path], Dict[str, Path]]:
        by_name: Dict[str, Path] = {}
        by_relative: Dict[str, Path] = {}
        for one_file in silly_root.rglob("*"):
            if one_file.is_file() and _is_valid_image_path(one_file):
                rel_key = one_file.relative_to(silly_root).as_posix()
                by_relative[rel_key] = one_file
                name_key = one_file.name
                if name_key not in by_name:
                    by_name[name_key] = one_file
        return by_name, by_relative


__all__ = ["HierarchicalImageDataset"]
