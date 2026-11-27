"""Arrange the NEU surface defect classification set (NEU-CLS) into class folders.

NEU-CLS ships either as one flat folder of files named like ``Cr_1.bmp`` or,
in some mirrors, already split into folders such as ``crazing/``. Both layouts
are accepted; images are copied to ``<out-dir>/<class_name>/``.
"""

import argparse
import shutil
from pathlib import Path
from typing import Optional

from src.dataset import IMAGE_EXTS

NEU_CLASSES = {
    "cr": "crazing",
    "in": "inclusion",
    "pa": "patches",
    "ps": "pitted_surface",
    "rs": "rolled-in_scale",
    "sc": "scratches",
}


def classify_path(path: Path) -> Optional[str]:
    prefix = path.stem.split("_")[0].lower()
    if prefix in NEU_CLASSES:
        return NEU_CLASSES[prefix]
    for part in reversed(path.parent.parts):
        name = part.lower().replace(" ", "_")
        if name in NEU_CLASSES.values():
            return name
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, required=True, help="Extracted NEU-CLS folder")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    counts = {name: 0 for name in NEU_CLASSES.values()}
    skipped = 0
    for path in sorted(args.src.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        cls_name = classify_path(path)
        if cls_name is None:
            skipped += 1
            continue
        dest_dir = args.out_dir / cls_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / path.name
        if dest.exists():
            dest = dest_dir / f"{path.parent.name}_{path.name}"
        shutil.copy2(path, dest)
        counts[cls_name] += 1

    for name, n in counts.items():
        print(f"  {name:<16} {n}")
    print(f"Copied {sum(counts.values())} images to {args.out_dir} (skipped {skipped})")
    if not any(counts.values()):
        raise SystemExit("No NEU-CLS images recognised. Check --src.")


if __name__ == "__main__":
    main()
