"""
Prepare a dataset downloaded in COCO JSON format (for example from Roboflow)
for the rest of the pipeline. It takes the place of split_dataset and
build_crops, which are specific to the Tapal camera images.

Run from the src folder:

    python -m preprocessing.prepare_coco --dataset wd_label
    python -m preprocessing.prepare_coco --dataset wd_label --no-synthetic

The dataset folder must hold train/, valid/ and test/, each with its images
and an _annotations.coco.json. Its settings are in datasets/<name>.json:

    images    the dataset folder, relative to the repository (or absolute)
    size      [width, height] every image is resized to (multiples of 32)
    upright   true if some images are stored turned by 90, 180 or 270 degrees
    kinds     what the start of a file name says about the image:
              "good", or a name for the kind of defect

What it does
    1. Reads the three annotation files. Images of one label are grouped by
       their original file name: Roboflow stores several altered copies of
       every training image, and they must be counted as one label.
    2. Sets aside labels whose name and annotation disagree (a "good" image
       with a defect marked on it, a "bad" one with none).
    3. Turns every image upright and resizes it.
    4. Turns the marked defect outlines into pixel masks.
    5. Writes the images in the folders the generator, training and
       evaluation read.

Which image goes where

    With synthetic defects (the default). Real defects are for testing only.
        train_ok      good labels of train/, every copy
        val_ok        good labels of valid/
        test_ok       good labels of test/
        test_not_ok   EVERY defective label of all three folders. Those of
                      train/ exist only as altered copies; one copy of each
                      is taken and its kind is marked "..._altered".

    With --no-synthetic. The dataset's own split, real defects in training.
        train_ok, train_not_ok      train/
        val_ok,   val_not_ok        valid/
        test_ok,  test_not_ok       test/

Outputs
    data/<run>/crops_aligned/<split>/*.png       the images
    data/<run>/masks/<split>/*.png               defect masks, same file names
    results/<run>/preprocessing/crops_log.csv    one row per image read
    results/<run>/preprocessing/sheet_<split>.jpg  contact sheets to check by eye
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from config import DATA_DIR, DATASET, PROFILE, REPO_ROOT, RESULTS_DIR, SYNTHETIC

CROPS_DIR = DATA_DIR / "crops_aligned"
MASKS_DIR = DATA_DIR / "masks"
PREPROCESSING_RESULTS_DIR = RESULTS_DIR / "preprocessing"
FOLDERS = ("train", "valid", "test")
SHEET_MAX = 24
REFERENCE_IMAGES = 60        # unaltered good images averaged into the "upright" reference


def kind_of(name: str) -> str:
    """'good', a defect kind, or '' if the file name matches nothing in the settings."""
    for prefix, kind in PROFILE["kinds"].items():
        if name.upper().startswith(prefix.upper()):
            return kind
    return ""


def read_folder(root: Path, folder: str) -> list:
    """One entry per image file: its label (original file name), kind and marked defects."""
    path = root / folder / "_annotations.coco.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Download the dataset in COCO JSON format and set \"images\" in "
                         f"datasets/{DATASET}.json to the folder that holds train/, valid/ and test/.")
    coco = json.loads(path.read_text())
    category = {c["id"]: c["name"].lower() for c in coco["categories"]}
    marked = defaultdict(list)
    for a in coco["annotations"]:
        if category[a["category_id"]] in ("defect", "defects", "bad", "ng", "not_ok", "anomaly"):
            marked[a["image_id"]].append(a)
    items = []
    for im in coco["images"]:
        name = im["file_name"]
        label = Path((im.get("extra") or {}).get("name") or re.sub(r"_(jpe?g|png|bmp)\.rf\..*$", "", name)).stem
        copy = re.search(r"\.rf\.([0-9a-f]{6})", name)
        items.append({"folder": folder, "file": root / folder / name, "label": label,
                      "copy": copy.group(1) if copy else "", "kind": kind_of(label),
                      "defects": marked[im["id"]], "width": im["width"], "height": im["height"]})
    return items


def defect_mask(item: dict) -> np.ndarray:
    mask = np.zeros((item["height"], item["width"]), np.uint8)
    for a in item["defects"]:
        polygons = a.get("segmentation") or []
        if isinstance(polygons, list) and polygons:
            for poly in polygons:
                cv2.fillPoly(mask, [np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)], 255)
        else:
            x, y, w, h = a["bbox"]
            cv2.rectangle(mask, (int(round(x)), int(round(y))), (int(round(x + w)), int(round(y + h))), 255, -1)
    return mask


def _small(img: np.ndarray) -> np.ndarray:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def turn_scores(img: np.ndarray, reference: np.ndarray) -> list:
    """How much the image looks like the upright reference after 0, 1, 2 and 3
    quarter turns (counter-clockwise)."""
    return [float((_small(np.rot90(img, k)) * reference).mean()) for k in range(4)]


def upright_reference(images: list) -> np.ndarray:
    """The average good image. "Upright" is the way most of the given images
    are stored; any that are turned are turned back before the final average."""
    reference = np.mean([_small(img) for img in images], axis=0)
    turns = [int(np.argmax(turn_scores(img, reference))) for img in images]
    return np.mean([_small(np.rot90(img, k)) for img, k in zip(images, turns)], axis=0)


def sharpness(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def _contact_sheet(crops: list, path: Path) -> None:
    if not crops:
        return
    crops = [crops[i] for i in np.linspace(0, len(crops) - 1, min(SHEET_MAX, len(crops))).astype(int)]
    crops = [cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA) for c in crops]
    cols = 6
    rows = int(np.ceil(len(crops) / cols))
    sheet = np.zeros((rows * 224, cols * 224, 3), np.uint8)
    for i, c in enumerate(crops):
        sheet[(i // cols) * 224:(i // cols + 1) * 224, (i % cols) * 224:(i % cols + 1) * 224] = c
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    if not PROFILE:
        raise SystemExit("This step is for datasets described in datasets/<name>.json. Add --dataset <name>.\n"
                         "The Tapal images use preprocessing.split_dataset and preprocessing.build_crops.")
    root = Path(PROFILE["images"])
    root = root if root.is_absolute() else REPO_ROOT / root
    width, height = PROFILE["size"]
    items = [it for folder in FOLDERS for it in read_folder(root, folder)]

    # ---------------------------------------------------------------- sort out the labels
    by_label = defaultdict(list)
    for it in items:
        by_label[(it["folder"], it["label"])].append(it)
    folders_of = defaultdict(set)
    for folder, label in by_label:
        folders_of[label].add(folder)
    shared = sorted(l for l, f in folders_of.items() if len(f) > 1)
    if shared:
        print(f"WARNING: {len(shared)} labels appear in more than one of train/valid/test: {shared[:5]}")

    for (folder, label), copies in by_label.items():
        kind = copies[0]["kind"]
        for it in copies:
            if not kind:
                it["use"] = "left out: file name matches no entry of 'kinds'"
            elif kind == "good" and any(c["defects"] for c in copies):
                it["use"] = "left out: named good but a defect is marked"
            elif kind != "good" and not it["defects"]:
                it["use"] = "left out: named defective but no defect is marked"
            else:
                it["use"] = ""

    # ---------------------------------------------------------------- upright reference
    reference = None
    if PROFILE.get("upright"):
        pool = [it for it in items if it["folder"] != "train" and it["kind"] == "good" and not it["use"]]
        if not pool:
            raise SystemExit("\"upright\": true needs unaltered good images in valid/ or test/ to compare against.")
        picks = [pool[i] for i in np.linspace(0, len(pool) - 1, min(REFERENCE_IMAGES, len(pool))).astype(int)]
        reference = upright_reference([cv2.imread(str(p["file"])) for p in picks])

    # ---------------------------------------------------------------- where each image goes
    def split_for(it: dict) -> str:
        good = it["kind"] == "good"
        if not SYNTHETIC:
            return {"train": "train", "valid": "val", "test": "test"}[it["folder"]] + ("_ok" if good else "_not_ok")
        if good:
            return {"train": "train_ok", "valid": "val_ok", "test": "test_ok"}[it["folder"]]
        return "test_not_ok"

    splits = ["train_ok", "val_ok", "test_ok", "test_not_ok"] + ([] if SYNTHETIC else ["train_not_ok", "val_not_ok"])
    for split in splits:
        for d in (CROPS_DIR / split, MASKS_DIR / split):
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("*.png"):
                old.unlink()
    PREPROCESSING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- read, turn, resize
    prepared = defaultdict(list)          # split -> [(item, image, mask)]
    missing = 0
    for it in items:
        if it["use"]:
            continue
        img = cv2.imread(str(it["file"]))
        if img is None:
            it["use"] = "left out: image file missing or unreadable"
            missing += 1
            continue
        mask = defect_mask(it)
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        it["turns"], it["turn_margin"] = 0, ""
        if reference is not None:
            scores = turn_scores(img, reference)
            it["turns"] = int(np.argmax(scores))
            it["turn_margin"] = round(max(scores) - sorted(scores)[-2], 3)     # small = the choice was a close call
        img, mask = np.rot90(img, it["turns"]), np.rot90(mask, it["turns"])
        it["sharpness"] = sharpness(img)
        img = cv2.resize(np.ascontiguousarray(img), (width, height), interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize(np.ascontiguousarray(mask), (width, height), interpolation=cv2.INTER_NEAREST)
        prepared[split_for(it)].append((it, img, mask))

    # Defective labels of train/ are tested through ONE of their altered copies:
    # the sharpest of those stored upright, so the test image is as close to
    # the original photograph as the download allows.
    if SYNTHETIC:
        keep, best = [], {}
        for entry in prepared["test_not_ok"]:
            it = entry[0]
            if it["folder"] != "train":
                keep.append(entry)
                continue
            rank = (it["turns"] == 0, it["sharpness"])
            if it["label"] not in best or rank > best[it["label"]][0]:
                best[it["label"]] = (rank, entry)
        chosen = {id(e[0]) for _, e in best.values()}
        for entry in prepared["test_not_ok"]:
            if entry[0]["folder"] == "train" and id(entry[0]) not in chosen:
                entry[0]["use"] = "left out: another copy of this label is the test image"
        prepared["test_not_ok"] = keep + [e for _, e in best.values()]

    # ---------------------------------------------------------------- write
    for split in splits:
        entries = sorted(prepared[split], key=lambda e: (e[0]["folder"], e[0]["label"], e[0]["copy"]))
        for i, (it, img, mask) in enumerate(entries):
            status = it["kind"]
            if SYNTHETIC and split == "test_not_ok" and it["folder"] == "train":
                status += "_altered"
            stem = it["label"] + (f".{it['copy']}" if it["folder"] == "train" and it["copy"] else "")
            it["crop"], it["split"], it["status"] = f"{split}_{i:04d}_{stem}.png", split, status
            cv2.imwrite(str(CROPS_DIR / split / it["crop"]), img)
            if split.endswith("not_ok"):
                cv2.imwrite(str(MASKS_DIR / split / it["crop"]), mask)
        _contact_sheet([e[1] for e in entries], PREPROCESSING_RESULTS_DIR / f"sheet_{split}.jpg")

    with open(PREPROCESSING_RESULTS_DIR / "crops_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "crop", "path", "label", "annotated_status", "source_folder", "quarter_turns", "turn_margin",
                         "defects_marked", "left_out"])
        for it in items:
            writer.writerow([it.get("split", ""), it.get("crop", ""), str(it["file"]), it["label"], it.get("status", it["kind"]),
                             it["folder"], it.get("turns", ""), it.get("turn_margin", ""), len(it["defects"]), it["use"]])

    # ---------------------------------------------------------------- report
    print(f"{len(items)} image files of {len(folders_of)} labels in {root}")
    for split in splits:
        entries = prepared[split]
        labels = len({(e[0]["folder"], e[0]["label"]) for e in entries})
        line = f"  {split:>12}: {len(entries):5d} images of {labels:4d} labels"
        if split.endswith("not_ok"):
            line += " | " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(e[0]["status"] for e in entries).items()))
        print(line)
    if reference is not None:
        turned = Counter(it.get("turns") for it in items if "turns" in it)
        print("  turned upright: " + ", ".join(f"{90 * k} degrees {turned[k]}" for k in sorted(turned)))
        close = [it for it in items if it.get("turn_margin") != "" and it.get("turn_margin", 1) < 0.03]
        if close:
            print(f"  {len(close)} of these were close calls (turn_margin under 0.03 in crops_log.csv); check them on the sheets.")
    left = Counter(it["use"] for it in items if it["use"])
    for reason, n in sorted(left.items()):
        print(f"  {n:5d} images {reason}")
    conflicts = sorted({it["label"] for it in items if it["use"].startswith("left out: named")})
    if conflicts:
        print(f"  labels whose name and annotation disagree ({len(conflicts)}): {', '.join(conflicts)}")
    if missing:
        print(f"WARNING: {missing} image files listed in the annotations were not found.")
    for split in ("train_ok", "val_ok", "test_ok", "test_not_ok"):
        if not prepared[split]:
            raise SystemExit(f"No images ended up in {split}. Check \"kinds\" in datasets/{DATASET}.json.")
    print(f"Images: {CROPS_DIR}\nLog and contact sheets: {PREPROCESSING_RESULTS_DIR}")
    print("Look at the contact sheets: every image must be upright.")


if __name__ == "__main__":
    main()
