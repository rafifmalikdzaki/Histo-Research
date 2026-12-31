from pathlib import Path

import pandas as pd
import torch
import torchvision

__all__ = [
    "DATASET_ALIASES",
    "DATASET_CATALOG",
    "SPLIT_NAMES",
    "FolderTileDataset",
    "ImageDataset",
    "canonical_dataset_name",
    "create_dataset",
    "list_datasets",
    "load_folder_dataset",
    "load_metadata",
    "split_csv_path",
]

# Public split contract: CSV builders write train/test, and training validates
# on the held-out test split. There is no separate val CSV in this library.
SPLIT_NAMES: tuple[str, str] = ("train", "test")

# Short CLI aliases -> canonical directory / registry names.
DATASET_ALIASES: dict[str, str] = {
    "hepar": "HeparUnifiedPNG",
    "pannuke": "PANnuke",
    "HeparUnifiedPNG": "HeparUnifiedPNG",
    "PANnuke": "PANnuke",
}

# Map a logical dataset name to (csv filename stem, candidate image subdirs).
# Images are resolved against the FIRST candidate subdir that exists on disk.
# For Hepar the flat `tiles/` directory is the single source of truth (the old
# train/ and test/ folders were the leaky per-tile physical split).
_DATASET_REGISTRY = {
    "HeparUnifiedPNG": {"csv_stem": "hepar", "image_dirs": ["tiles", "."]},
    "PANnuke": {"csv_stem": "pannuke", "image_dirs": [".", "tiles"]},
}

# Public catalog. Hepar is the liver training set. PanNuke is the public
# external histopathology set already wired into the train/extract CLI.
DATASET_CATALOG: dict[str, dict[str, str]] = {
    "hepar": {
        "alias": "hepar",
        "directory": "HeparUnifiedPNG",
        "role": "liver training tiles",
        "csv_stem": "hepar",
        "images": "data/processed/HeparUnifiedPNG/tiles/",
    },
    "pannuke": {
        "alias": "pannuke",
        "directory": "PANnuke",
        "role": "external histopathology tiles",
        "csv_stem": "pannuke",
        "images": "data/processed/PANnuke/",
    },
}


def canonical_dataset_name(name: str) -> str:
    """Return the canonical dataset directory name for a CLI alias or full name."""
    key = name.strip()
    if key in DATASET_ALIASES:
        return DATASET_ALIASES[key]
    lowered = key.lower()
    if lowered in DATASET_ALIASES:
        return DATASET_ALIASES[lowered]
    return key


def _dataset_spec(dataset_name: str):
    canonical = canonical_dataset_name(dataset_name)
    if canonical in _DATASET_REGISTRY:
        return _DATASET_REGISTRY[canonical]
    # Fallback: derive a csv stem from the name, search common subdirs.
    return {"csv_stem": canonical.lower(), "image_dirs": ["tiles", "."]}


def split_csv_candidates(
    subset: str, dataset_name: str, image_path: str | Path | None = None
) -> list[Path]:
    """Return candidate CSV paths for a split, newest naming first."""
    root = Path(image_path) if image_path is not None else Path("./data/processed")
    spec = _dataset_spec(dataset_name)
    candidates = [root / f"{subset}_{spec['csv_stem']}.csv"]
    # Older PanNuke exports used bare train.csv / test.csv.
    if canonical_dataset_name(dataset_name) == "PANnuke":
        candidates.append(root / f"{subset}.csv")
    return candidates


def split_csv_path(subset: str, dataset_name: str, image_path: str | Path | None = None) -> Path:
    """Return the first existing split CSV, or the canonical path if none exist."""
    candidates = split_csv_candidates(subset, dataset_name, image_path)
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _resolve_image_base(image_path: Path, dataset_name: str, image_dirs) -> Path:
    for sub in image_dirs:
        candidate = image_path / dataset_name / sub if sub != "." else image_path / dataset_name
        if candidate.exists():
            return candidate
    # Default to the dataset root even if missing; downstream checks will warn.
    return image_path / dataset_name


def load_metadata(
    subset: str, image_path: str | None = None, dataset_name: str = "HeparUnifiedPNG"
) -> pd.DataFrame:
    """Load the split CSV and return a DataFrame with a resolved absolute `path`
    column plus all biology metadata columns (treatment_group, diet,
    magnification, specimen_id, ...) when present.

    Training is unsupervised; these labels are used only for evaluation.
    """
    root = Path(image_path) if image_path is not None else Path("./data/processed")
    canonical = canonical_dataset_name(dataset_name)
    spec = _dataset_spec(canonical)
    csv_path = split_csv_path(subset, canonical, root)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV for dataset '{canonical}' subset '{subset}' not found at {csv_path}"
        )

    df = pd.read_csv(csv_path)
    base = _resolve_image_base(root, canonical, spec["image_dirs"])

    # `Image` may be a bare filename (new format) or carry a legacy train/ or
    # test/ prefix; strip any directory component and resolve against `base`.
    df["path"] = df["Image"].apply(lambda x: base / Path(str(x)).name)

    missing = [p for p in df["path"] if not Path(p).exists()]
    if missing:
        print(f"Warning: {len(missing)} image files are missing (e.g. {missing[:3]}).")
    return df


def create_dataset(
    subset: str, image_path: str | None = None, dataset_name: str = "HeparUnifiedPNG"
):
    """Backward-compatible loader returning (image_paths, labels).

    `labels` is the integer `label` column when present (treatment group),
    otherwise the last column (legacy dummy compatibility).
    """
    df = load_metadata(subset, image_path, dataset_name)
    X = df["path"]
    label_col = "label" if "label" in df.columns else df.columns[-1]
    y = torch.from_numpy(df[label_col].to_numpy())
    return X, y


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, labels, transform=None, device=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = Path(self.image_paths[idx])
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found at {img_path}")

        try:
            image = torchvision.io.read_image(img_path)
            image = image.type(torch.float32) / 255.0  # Normalize to [0, 1]
            return image, self.labels[idx]
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {str(e)}")


def list_datasets() -> list[dict[str, str]]:
    """Return the public dataset catalog in alias order."""
    return [DATASET_CATALOG[name] for name in ("hepar", "pannuke")]


class FolderTileDataset(torch.utils.data.Dataset):
    """Load RGB tiles from a flat image directory.

    This is the public loader for an external tile folder that is not one of
    the two registered datasets. Labels default to zeros when no CSV is given.
    """

    def __init__(self, image_dir: str | Path, csv_path: str | Path | None = None):
        self.image_dir = Path(image_dir)
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Tile directory not found at {self.image_dir}")
        if csv_path is None:
            paths = sorted(
                p
                for p in self.image_dir.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            )
            labels = torch.zeros(len(paths), dtype=torch.long)
        else:
            frame = pd.read_csv(csv_path)
            if "Image" not in frame.columns:
                raise ValueError(f"{csv_path} must contain an Image column")
            paths = [self.image_dir / Path(str(name)).name for name in frame["Image"]]
            label_col = "label" if "label" in frame.columns else frame.columns[-1]
            labels = torch.as_tensor(frame[label_col].to_numpy())
        if not paths:
            raise ValueError(f"No tile images found in {self.image_dir}")
        self.image_paths = paths
        self.labels = labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = Path(self.image_paths[idx])
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found at {img_path}")
        image = torchvision.io.read_image(str(img_path))
        image = image.type(torch.float32) / 255.0
        return image, self.labels[idx]


def load_folder_dataset(
    image_dir: str | Path, csv_path: str | Path | None = None
) -> FolderTileDataset:
    """Build a :class:`FolderTileDataset` for an external tile directory."""
    return FolderTileDataset(image_dir, csv_path=csv_path)
