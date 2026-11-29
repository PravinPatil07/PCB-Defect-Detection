# ================================================================
# PCBVISION AI V5 — Roboflow PCB defect detection (Kaggle, GPU)
#
# Models: YOLO11s, YOLO11m, Faster R-CNN R50-FPN (COCO init),
#         VGG19 + ResNet50 fusion Faster R-CNN (documented in README)
#
# Metric sources
#   AP / mAP : pycocotools COCOeval, maxDets=[1,10,100], for every model.
#              Stacker AP uses its full NMS-ranked output (no F1 threshold).
#   P/R/F1   : greedy VOC-style matching at IoU 0.5 at a FIXED threshold.
#   YOLO     : Ultralytics val() on test, as a cross-check only.
#
# Checkpoint selection
#   Torchvision : epoch with best validation COCO AP50.
#   YOLO        : Ultralytics best.pt (fitness = 0.1*mAP50 + 0.9*mAP50-95).
#
# Protocol
#   Thresholds are tuned on validation only. Test is scored once per run
#   (a flag file blocks re-scoring). Validation numbers are optimistic.
#
# Output: /kaggle/working/PCBVision_runs/<RUN_ID>_<RUN_MODE>/
# ================================================================

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONHASHSEED", "42")

import sys, io, json, math, random, shutil, zipfile, subprocess, warnings, contextlib, platform
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np


def ensure(import_name, pip_name):
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


for _mod, _pkg in [
    ("ultralytics", "ultralytics"),
    ("sklearn", "scikit-learn"),
    ("pycocotools", "pycocotools"),
    ("tqdm", "tqdm"),
    ("joblib", "joblib"),
    ("yaml", "pyyaml"),
]:
    ensure(_mod, _pkg)

import yaml
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR
from torchvision.transforms import functional as TF
from torchvision.transforms import ColorJitter
from torchvision.models import vgg19, VGG19_Weights, resnet50, ResNet50_Weights
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
    FasterRCNN,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import box_iou, batched_nms, MultiScaleRoIAlign

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score

from ultralytics import YOLO

# ------------------------------ CONFIG -----------------------------

RUN_MODE = "full"            # "smoke": quick end-to-end check | "full": real run
ALLOW_CPU_SMOKE = False      # CPU smoke is for debugging code paths only

# REQUIRED: folder containing data.yaml, train/, valid/, test/
DATASET_ROOT = "/kaggle/input/datasets/tphclunpeaconist/deeppcb"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
WORK_ROOT = Path("/kaggle/working/PCBVision_runs")
RUN_DIR = WORK_ROOT / f"{RUN_ID}_{RUN_MODE}"
MODEL_DIR = RUN_DIR / "models"
RESULT_DIR = RUN_DIR / "results"
PRED_DIR = RUN_DIR / "predictions"
AUDIT_DIR = RUN_DIR / "audit"
SAMPLE_DIR = RUN_DIR / "samples"
ZIP_PATH = WORK_ROOT / f"PCBVision_{RUN_ID}_{RUN_MODE}.zip"

SEED = 42
IMG_SIZE = 640
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

MAX_DET = 100                # detections kept per image, for every model
CONF_THRESHOLD = 0.001       # lowest score kept anywhere
IOU_THRESHOLD = 0.50         # matching IoU for P/R/F1 and stacker labels
NMS_IOU = 0.50               # class-wise NMS on stacker output
MAX_BAD_LINE_FRACTION = 0.01 # abort if more label lines than this are malformed
DHASH_MAX_DIST = 4           # Hamming distance treated as near-duplicate
NUM_WORKERS = 2

YOLO_WEIGHTS = {"YOLO11s": "yolo11s.pt", "YOLO11m": "yolo11m.pt"}
YOLO_BATCH = -1              # Ultralytics AutoBatch, sized to free GPU memory
YOLO_EPOCHS = 30
YOLO_PATIENCE = 8
YOLO_FRACTION = 1.0

TORCH_EPOCHS = 15
TORCH_PATIENCE = 5
TORCH_BATCH = 2              # T4-safe for 640 px Faster R-CNN with AMP
TORCH_PRED_BATCH = 2
TORCH_LR = 1e-4
WARMUP_STEPS = 300
GRAD_CLIP = 10.0
SMOKE_LIMIT = 40             # images per split in smoke mode

# ---------------------------- SEEDING ------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ----------------------------- DEVICE ------------------------------

USE_CUDA = torch.cuda.is_available()
if not USE_CUDA and (RUN_MODE == "full" or not ALLOW_CPU_SMOKE):
    raise RuntimeError(
        "No CUDA GPU detected. In Kaggle set Settings > Accelerator to GPU "
        "and restart. CPU runs are allowed only with RUN_MODE='smoke' and "
        "ALLOW_CPU_SMOKE=True."
    )
if RUN_MODE == "smoke":
    YOLO_EPOCHS, TORCH_EPOCHS = 1, 1
    YOLO_FRACTION = 0.1
    YOLO_BATCH = 8 if USE_CUDA else 2
elif RUN_MODE != "full":
    raise ValueError("RUN_MODE must be 'smoke' or 'full'")

DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
YOLO_DEVICE = 0 if USE_CUDA else "cpu"
if USE_CUDA:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


if RUN_DIR.exists():
    raise FileExistsError(f"{RUN_DIR} exists. Each run needs a fresh folder.")
for _d in [RUN_DIR, MODEL_DIR, RESULT_DIR, PRED_DIR, AUDIT_DIR, SAMPLE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

banner(f"PCBVision AI V5 | run {RUN_ID} | mode {RUN_MODE}")
print("Device:", DEVICE, "| Torch:", torch.__version__,
      "| Torchvision:", torchvision.__version__)
if USE_CUDA:
    print("GPU:", torch.cuda.get_device_name(0))

overall = tqdm(total=9, desc="Overall", position=0)

# ------------------------ DATASET DISCOVERY ------------------------

SPLIT_ALIASES = {"train": ["train"], "valid": ["valid", "val"], "test": ["test"]}


def split_dir(root, split):
    for name in SPLIT_ALIASES[split]:
        d = root / name
        if (d / "images").is_dir() and (d / "labels").is_dir():
            return d
    return None


def find_dataset_root():
    p = Path(DATASET_ROOT)
    if not (p / "data.yaml").exists():
        base = Path("/kaggle/input")
        found = sorted(str(y.parent) for y in base.rglob("data.yaml")) if base.exists() else []
        raise FileNotFoundError(
            f"DATASET_ROOT={p} has no data.yaml.\n"
            "data.yaml files under /kaggle/input:\n  "
            + ("\n  ".join(found) if found else "(none)")
        )
    missing = [s for s in SPLIT_ALIASES if split_dir(p, s) is None]
    if missing:
        raise FileNotFoundError(f"DATASET_ROOT is missing splits: {missing}")
    return p


DATASET = find_dataset_root()
DATA_YAML = DATASET / "data.yaml"
SPLIT_DIRS = {s: split_dir(DATASET, s) for s in SPLIT_ALIASES}

with open(DATA_YAML) as f:
    _cfg = yaml.safe_load(f)
_names = _cfg["names"]
if isinstance(_names, dict):
    _names = [_names[k] for k in sorted(_names)]
CLASS_NAMES = [str(n) for n in _names]
NUM_CLASSES = len(CLASS_NAMES)
TV_CLASS_NAMES = ["background"] + CLASS_NAMES
CATEGORIES = [{"id": i + 1, "name": n} for i, n in enumerate(CLASS_NAMES)]

print("\nDataset root:", DATASET)
print("Classes:", CLASS_NAMES)
for s, d in SPLIT_DIRS.items():
    print(f"  {s:5s} -> {d.relative_to(DATASET).as_posix()}")

# ------------------------- LABEL AUDIT + LOADING -------------------

AUDIT = Counter()
AUDIT_LOG = []
BAD_KINDS = {"non_numeric", "class_out_of_range", "bad_token_count",
             "zero_area", "normalised_out_of_range"}


def note(kind, where, detail=""):
    AUDIT[kind] += 1
    if len(AUDIT_LOG) < 5000:
        AUDIT_LOG.append({"issue": kind, "where": str(where), "detail": str(detail)})


def parse_label(path, w, h):
    """
    YOLO detection: 'cls xc yc bw bh' (normalised).
    YOLO segmentation polygons are converted to their bounding box.
    Every malformed line is recorded in the audit, not silently dropped.
    """
    boxes, labels, seen = [], [], set()
    for ln, raw in enumerate(path.read_text(errors="ignore").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        AUDIT["lines_total"] += 1
        where = f"{path}:{ln}"
        t = s.split()
        try:
            cls = int(float(t[0]))
            vals = [float(v) for v in t[1:]]
        except ValueError:
            note("non_numeric", where, s)
            continue
        if not 0 <= cls < NUM_CLASSES:
            note("class_out_of_range", where, f"cls={cls}")
            continue

        if len(vals) == 4:
            xc, yc, bw, bh = vals
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                note("normalised_out_of_range", where, s)
            x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
            x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            note("polygon_converted", where, "")
            xs = np.array(vals[0::2]) * w
            ys = np.array(vals[1::2]) * h
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        else:
            note("bad_token_count", where, s)
            continue

        x1, x2 = min(max(float(x1), 0.0), w), min(max(float(x2), 0.0), w)
        y1, y2 = min(max(float(y1), 0.0), h), min(max(float(y2), 0.0), h)
        if x2 <= x1 or y2 <= y1:
            note("zero_area", where, s)
            continue

        key = (cls, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))
        if key in seen:
            note("duplicate_box", where, s)   # exact duplicate: dropped
            continue
        seen.add(key)
        boxes.append([x1, y1, x2, y2])
        labels.append(cls)

    return (np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(labels, dtype=np.int64))


def label_index(labels_root):
    """Index label files by stem, searching nested folders."""
    idx, dup = {}, 0
    for p in labels_root.rglob("*.txt"):
        if p.stem in idx:
            dup += 1
        else:
            idx[p.stem] = p
    return idx, dup


def dhash(img):
    """64-bit difference hash. Near-identical images give small Hamming distances."""
    g = img.convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    v = 0
    for b in (a[:, 1:] > a[:, :-1]).flatten():
        v = (v << 1) | int(b)
    return v


def load_split(split):
    root = SPLIT_DIRS[split]
    img_paths = sorted(p for p in (root / "images").rglob("*")
                       if p.suffix.lower() in IMG_EXTS)
    lbl_idx, dup = label_index(root / "labels")
    if dup:
        note("duplicate_label_stem", split, f"{dup} files share a stem")

    items, stems = [], set()
    for p in tqdm(img_paths, desc=f"Parsing {split}", leave=False):
        stems.add(p.stem)
        with Image.open(p) as im:
            w, h = im.size
            hv = dhash(im)
        lp = lbl_idx.get(p.stem)
        if lp is None:
            note("image_without_label", p, "treated as negative")
            boxes, labels = np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
        else:
            boxes, labels = parse_label(lp, w, h)
        items.append({"image_path": str(p), "width": w, "height": h,
                      "boxes": boxes, "labels": labels, "dhash": hv})

    for stem, lp in lbl_idx.items():
        if stem not in stems:
            note("orphan_label", lp, "no matching image")

    n_boxes = sum(len(it["labels"]) for it in items)
    n_empty = sum(1 for it in items if len(it["labels"]) == 0)
    print(f"{split:5s}: {len(items):5d} images | {n_empty} empty | {n_boxes} boxes")
    return items


banner("Loading and auditing annotations")
ITEMS = {s: load_split(s) for s in SPLIT_ALIASES}
if any(len(ITEMS[s]) == 0 for s in ITEMS):
    raise RuntimeError("At least one split has no images.")

lines = AUDIT["lines_total"]
bad = sum(AUDIT[k] for k in BAD_KINDS)
frac = bad / max(lines, 1)
print(f"\nLabel audit: {lines} lines, {bad} malformed ({frac:.4%})")
for k, v in sorted(AUDIT.items()):
    print(f"  {k:24s} {v}")
pd.DataFrame(AUDIT_LOG, columns=["issue", "where", "detail"]).to_csv(
    AUDIT_DIR / "label_audit_log.csv", index=False)
with open(AUDIT_DIR / "label_audit_summary.json", "w") as f:
    json.dump(dict(AUDIT), f, indent=2)
if frac > MAX_BAD_LINE_FRACTION:
    raise RuntimeError(f"{frac:.2%} of label lines are malformed (limit "
                       f"{MAX_BAD_LINE_FRACTION:.0%}). See audit/label_audit_log.csv.")

# ------------------------ LEAKAGE AUDIT ----------------------------


def source_id(path):
    # Roboflow names look like "00041011_test_jpg.rf.<hash>.jpg"
    return Path(path).stem.split("_")[0]


src = {s: {source_id(it["image_path"]) for it in ITEMS[s]} for s in ITEMS}
leak_rows = []
for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
    ov = src[a] & src[b]
    print(f"Source-ID overlap {a}/{b}: {len(ov)}"
          + ("  <-- POSSIBLE LEAKAGE" if ov else ""))
    leak_rows.append({"pair": f"{a}/{b}", "type": "source_id_overlap", "count": len(ov)})


def near_duplicates(a_items, b_items, tag):
    pairs = []
    for x in a_items:
        for y in b_items:
            d = bin(x["dhash"] ^ y["dhash"]).count("1")
            if d <= DHASH_MAX_DIST:
                pairs.append({"pair": tag, "a": x["image_path"],
                              "b": y["image_path"], "hamming": d})
    return pairs


near_pairs = []
for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
    p = near_duplicates(ITEMS[a], ITEMS[b], f"{a}/{b}")
    near_pairs += p
    print(f"Near-duplicate pairs {a}/{b} (dHash <= {DHASH_MAX_DIST}): {len(p)}")
    leak_rows.append({"pair": f"{a}/{b}", "type": "near_duplicate", "count": len(p)})
pd.DataFrame(near_pairs, columns=["pair", "a", "b", "hamming"]).to_csv(
    AUDIT_DIR / "near_duplicate_pairs.csv", index=False)
pd.DataFrame(leak_rows).to_csv(AUDIT_DIR / "leakage_summary.csv", index=False)
print("PCB boards look alike, so near-duplicate hits can be false alarms. "
      "Inspect audit/near_duplicate_pairs.csv before trusting test numbers.")

for s in ITEMS:
    counts = {c: 0 for c in CLASS_NAMES}
    for it in ITEMS[s]:
        for l in it["labels"]:
            counts[CLASS_NAMES[int(l)]] += 1
    print(f"Class counts [{s}]:", counts)


def draw_boxes(item, boxes, labels, scores=None):
    img = Image.open(item["image_path"]).convert("RGB")
    d = ImageDraw.Draw(img)
    for i, (b, l) in enumerate(zip(boxes, labels)):
        d.rectangle([float(v) for v in b], outline=(255, 0, 0), width=2)
        txt = CLASS_NAMES[int(l)]
        if scores is not None:
            txt += f" {float(scores[i]):.2f}"
        d.text((float(b[0]), max(0.0, float(b[1]) - 10)), txt, fill=(255, 0, 0))
    return img


for k, it in enumerate(random.sample(ITEMS["train"], min(3, len(ITEMS["train"])))):
    draw_boxes(it, it["boxes"], it["labels"]).save(RESULT_DIR / f"label_sanity_{k}.jpg")

if RUN_MODE == "smoke":
    for s in ITEMS:
        ITEMS[s] = ITEMS[s][:SMOKE_LIMIT]
    print(f"Smoke mode: {SMOKE_LIMIT} images per split")

overall.update(1)

# ------------------------- GROUND TRUTH ----------------------------


def gt_of(items):
    return [{"boxes": torch.from_numpy(it["boxes"]).float(),
             "labels": torch.from_numpy(it["labels"]).long()}   # 0-based
            for it in items]


GT = {s: gt_of(ITEMS[s]) for s in ITEMS}

# ------------------------- YOLO DATA YAML --------------------------

YOLO_YAML = RUN_DIR / "pcb_yolo.yaml"
with open(YOLO_YAML, "w") as f:
    yaml.safe_dump({
        "path": str(DATASET),
        "train": SPLIT_DIRS["train"].relative_to(DATASET).as_posix() + "/images",
        "val": SPLIT_DIRS["valid"].relative_to(DATASET).as_posix() + "/images",
        "test": SPLIT_DIRS["test"].relative_to(DATASET).as_posix() + "/images",
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES,
    }, f, sort_keys=False)

# --------------------------- TORCH DATA ----------------------------


def seed_worker(worker_id):
    random.seed(SEED + worker_id)
    np.random.seed(SEED + worker_id)


class DetDataset(Dataset):
    """Torchvision targets: labels are 1-based (0 is background)."""

    def __init__(self, items, train=False):
        self.items = items
        self.train = train
        self.jitter = ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = Image.open(it["image_path"]).convert("RGB")
        W, H = img.size
        boxes = torch.from_numpy(it["boxes"].copy()).float()
        labels = torch.from_numpy(it["labels"].copy()).long() + 1

        if self.train:
            if random.random() < 0.5:
                img = TF.hflip(img)
                boxes = torch.stack([W - boxes[:, 2], boxes[:, 1],
                                     W - boxes[:, 0], boxes[:, 3]], dim=1)
            if random.random() < 0.5:
                img = TF.vflip(img)
                boxes = torch.stack([boxes[:, 0], H - boxes[:, 3],
                                     boxes[:, 2], H - boxes[:, 1]], dim=1)
            if random.random() < 0.5:
                img = self.jitter(img)

        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        target = {"boxes": boxes.reshape(-1, 4), "labels": labels,
                  "image_id": torch.tensor([idx]), "area": area,
                  "iscrowd": torch.zeros(len(labels), dtype=torch.int64)}
        return TF.to_tensor(img), target


def collate(batch):
    return tuple(zip(*batch))


TRAIN_LOADER = DataLoader(
    DetDataset(ITEMS["train"], train=True), batch_size=TORCH_BATCH, shuffle=True,
    num_workers=NUM_WORKERS, collate_fn=collate, pin_memory=USE_CUDA,
    worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(SEED),
)

# ------------------------------ MODELS -------------------------------

_COCO_SD = None


def get_coco_state():
    global _COCO_SD
    if _COCO_SD is None:
        _COCO_SD = FasterRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=True)
    return _COCO_SD


def build_frcnn(num_classes, pretrained=True):
    """Standard torchvision Faster R-CNN R50-FPN with default FPN anchors."""
    m = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
        weights_backbone=None,
        min_size=IMG_SIZE, max_size=IMG_SIZE,
        box_score_thresh=CONF_THRESHOLD,
        box_detections_per_img=MAX_DET,
    )
    m.roi_heads.box_predictor = FastRCNNPredictor(
        m.roi_heads.box_predictor.cls_score.in_features, num_classes
    )
    return m


class VGGResNetFusion(nn.Module):
    """
    Custom backbone, stride 16 output, 256 channels.

    VGG19 features[:27] (through conv4_4 ReLU) give 512 ch at stride 8.
    They are resampled to the stride-16 grid of ResNet50 layer3 (1024 ch).
    Both are projected to 256 ch, concatenated, and fused by two 3x3 convs.

    Frozen: VGG19 entirely, ResNet50 conv1..layer2.
    Trainable: ResNet50 layer3, projections, fusion convs.
    All BatchNorm layers stay in eval mode (batch size is 2), so the fusion
    convs use GroupNorm.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1 if pretrained else None)
        res = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)

        self.vgg = vgg.features[:27]
        self.res = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool,
                                 res.layer1, res.layer2, res.layer3)

        for p in self.vgg.parameters():
            p.requires_grad_(False)
        for mod in list(self.res)[:6]:          # conv1 .. layer2
            for p in mod.parameters():
                p.requires_grad_(False)

        self.vgg_proj = nn.Conv2d(512, 256, kernel_size=1)
        self.res_proj = nn.Conv2d(1024, 256, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.GroupNorm(32, 256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.GroupNorm(32, 256), nn.ReLU(inplace=True),
        )
        self.out_channels = 256

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            v = self.vgg(x)                          # stride 8, 512 ch
        r = self.res(x)                              # stride 16, 1024 ch
        v = self.vgg_proj(v)
        v = F.interpolate(v, size=r.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([v, self.res_proj(r)], dim=1))
        return OrderedDict([("0", fused)])


def build_fusion(num_classes, pretrained=True):
    # One feature map (stride 16). 3 anchors per location, matching the
    # COCO RPN head shapes so its classifier and regressor can load.
    anchors = AnchorGenerator(sizes=((16, 32, 64),), aspect_ratios=((1.0,),))
    roi_pool = MultiScaleRoIAlign(featmap_names=["0"], output_size=7, sampling_ratio=2)
    return FasterRCNN(
        VGGResNetFusion(pretrained=pretrained),
        num_classes=num_classes,
        rpn_anchor_generator=anchors,
        box_roi_pool=roi_pool,
        min_size=IMG_SIZE, max_size=IMG_SIZE,
        box_score_thresh=CONF_THRESHOLD,
        box_detections_per_img=MAX_DET,
    )


def init_from_coco(model, coco_sd):
    """
    Copy COCO RPN and box-head tensors where name and shape match.
    COCO's RPN was trained on FPN features, and this backbone is not FPN,
    so the copied weights are a warm start, not a faithful transfer.
    Returns a report of loaded and skipped tensors.
    """
    own = model.state_dict()
    loaded, skipped = Counter(), []
    for k, v in coco_sd.items():
        if not k.startswith(("rpn.head.", "roi_heads.box_head.")):
            continue
        if k in own and own[k].shape == v.shape:
            own[k] = v
            loaded["." .join(k.split(".")[:3])] += 1
        else:
            skipped.append({"key": k, "coco_shape": list(v.shape),
                            "model_shape": list(own[k].shape) if k in own else None})
    model.load_state_dict(own)
    return dict(loaded), skipped


FOLDERS = {"FasterRCNN": "faster_rcnn_resnet50_fpn", "Fusion": "vgg19_resnet50_fusion"}
BUILDERS = {
    "FasterRCNN": lambda pre: build_frcnn(NUM_CLASSES + 1, pre),
    "Fusion": lambda pre: build_fusion(NUM_CLASSES + 1, pre),
}

# ----------------------------- METRICS -------------------------------


def finalize(p):
    """Sort by score and keep at most MAX_DET detections per image."""
    s = p["scores"].float().cpu()
    order = torch.argsort(s, descending=True)[:MAX_DET]
    return {"boxes": p["boxes"].float().cpu()[order].reshape(-1, 4),
            "scores": s[order],
            "labels": p["labels"].long().cpu()[order]}


def empty_pred():
    return {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0),
            "labels": torch.zeros(0, dtype=torch.long)}


def coco_eval(preds, items):
    """
    Official COCO evaluation via pycocotools with the standard maxDets
    [1, 10, 100]. Labels in preds are 0-based.
    """
    images, anns, dets = [], [], []
    aid = 1
    for i, (p, it) in enumerate(zip(preds, items), start=1):
        images.append({"id": i, "width": it["width"], "height": it["height"],
                       "file_name": Path(it["image_path"]).name})
        for (x1, y1, x2, y2), l in zip(it["boxes"].tolist(), it["labels"].tolist()):
            anns.append({"id": aid, "image_id": i, "category_id": l + 1,
                         "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            aid += 1
        for (x1, y1, x2, y2), s, l in zip(p["boxes"].tolist(),
                                          p["scores"].tolist(),
                                          p["labels"].tolist()):
            dets.append({"image_id": i, "category_id": l + 1,
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})

    if not dets or not anns:
        return {"AP50_95": 0.0, "AP50": 0.0,
                "per_class_AP50": {c: 0.0 for c in CLASS_NAMES}}

    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": CATEGORIES}
    gt.createIndex()
    dt = gt.loadRes(dets)
    E = COCOeval(gt, dt, "bbox")
    E.params.maxDets = [1, 10, 100]
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate()
        E.accumulate()
        E.summarize()

    prec = E.eval["precision"]           # [T, R, K, A, M]
    per = {}
    for k, name in enumerate(CLASS_NAMES):
        p = prec[0, :, k, 0, 2]          # IoU .50, all areas, maxDets 100
        p = p[p > -1]
        per[name] = float(p.mean()) if p.size else float("nan")
    return {"AP50_95": float(E.stats[0]), "AP50": float(E.stats[1]),
            "per_class_AP50": per}


def yolo_val_check(weights):
    try:
        r = YOLO(str(weights)).val(
            data=str(YOLO_YAML), split="test", imgsz=IMG_SIZE, batch=8,
            device=YOLO_DEVICE, verbose=False, plots=False)
        return {"Ultra_mAP50": float(r.box.map50), "Ultra_mAP50_95": float(r.box.map)}
    except Exception as e:
        print("Ultralytics val failed:", e)
        return {"Ultra_mAP50": float("nan"), "Ultra_mAP50_95": float("nan")}


def prepare(preds, gts):
    """Per class: detections sorted by score, with IoU matrices against GT."""
    cache = {}
    for c in range(NUM_CLASSES):
        scores, imgs, rows, ious, n_gt = [], [], [], {}, 0
        for i, (p, g) in enumerate(zip(preds, gts)):
            gb = g["boxes"][g["labels"] == c]
            n_gt += len(gb)
            m = (p["labels"] == c) & (p["scores"] >= CONF_THRESHOLD)
            k = int(m.sum())
            if k == 0:
                continue
            pb = p["boxes"][m].float()
            ps = p["scores"][m].float()
            ious[i] = (box_iou(pb, gb).numpy() if len(gb)
                       else np.zeros((k, 0), dtype=np.float32))
            scores.append(ps.numpy())
            imgs.append(np.full(k, i, dtype=np.int64))
            rows.append(np.arange(k, dtype=np.int64))
        if scores:
            s = np.concatenate(scores)
            im = np.concatenate(imgs)
            rw = np.concatenate(rows)
            order = np.argsort(-s, kind="stable")
            s, im, rw = s[order], im[order], rw[order]
        else:
            s = np.zeros(0)
            im = np.zeros(0, dtype=np.int64)
            rw = np.zeros(0, dtype=np.int64)
        cache[c] = {"scores": s, "imgs": im, "rows": rw, "ious": ious, "n_gt": n_gt}
    return cache


def tp_flags(pc, iou_thr):
    """Greedy VOC-style matching in score order. Returns TP flags."""
    used = {i: np.zeros(M.shape[1], dtype=bool) for i, M in pc["ious"].items()}
    tp = np.zeros(len(pc["scores"]))
    for k, (i, r) in enumerate(zip(pc["imgs"], pc["rows"])):
        M = pc["ious"][i]
        if M.shape[1] == 0:
            continue
        row = np.where(used[i], -1.0, M[r])
        j = int(row.argmax())
        if row[j] >= iou_thr:
            used[i][j] = True
            tp[k] = 1.0
    return tp


def operating_metrics(cache, tp50, thr):
    """
    P/R/F1 at a fixed score threshold. Greedy matching is in score order,
    so the matches above a threshold are the same as a matching run on those
    detections alone.
    """
    per, TP, FP, FN = {}, 0.0, 0.0, 0.0
    for c in range(NUM_CLASSES):
        pc = cache[c]
        keep = pc["scores"] >= thr
        tp = float(tp50[c][keep].sum())
        fp = int(keep.sum()) - tp
        fn = pc["n_gt"] - tp
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        F = 2 * P * R / max(P + R, 1e-9)
        per[CLASS_NAMES[c]] = {"precision": P, "recall": R, "f1": F,
                               "TP": int(tp), "FP": int(fp), "FN": int(fn),
                               "support": pc["n_gt"]}
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    P = TP / max(TP + FP, 1)
    R = TP / max(TP + FN, 1)
    F = 2 * P * R / max(P + R, 1e-9)
    return {"threshold": float(thr), "precision": float(P), "recall": float(R),
            "f1": float(F), "TP": int(TP), "FP": int(FP), "FN": int(FN),
            "per_class": per}


def eval_operating(preds, gts, thr):
    cache = prepare(preds, gts)
    tp50 = {c: tp_flags(cache[c], IOU_THRESHOLD) for c in cache}
    return operating_metrics(cache, tp50, thr)


def tune_threshold(preds, gts, grid, desc):
    """Pick the F1-maximising threshold on the given (validation) predictions."""
    cache = prepare(preds, gts)
    tp50 = {c: tp_flags(cache[c], IOU_THRESHOLD) for c in cache}
    best_t, best_f1 = None, -1.0
    for t in tqdm(grid, desc=desc, leave=False):
        f1 = operating_metrics(cache, tp50, float(t))["f1"]
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t

# ----------------------------- TRAINING ------------------------------


def make_scheduler(opt, total_steps):
    warm = max(1, min(WARMUP_STEPS, total_steps // 10))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        prog = min((step - warm) / max(1, total_steps - warm), 1.0)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))

    return LambdaLR(opt, factor)


@torch.no_grad()
def predict_torch(model, items, desc):
    """Inference in fp32. Labels are returned 0-based."""
    model.eval()
    out = []
    for i in tqdm(range(0, len(items), TORCH_PRED_BATCH), desc=desc, leave=False):
        chunk = items[i:i + TORCH_PRED_BATCH]
        imgs = [TF.to_tensor(Image.open(it["image_path"]).convert("RGB")).to(DEVICE)
                for it in chunk]
        for r in model(imgs):
            keep = r["labels"] > 0
            out.append(finalize({"boxes": r["boxes"][keep],
                                 "scores": r["scores"][keep],
                                 "labels": r["labels"][keep] - 1}))
    return out


def load_torch(name):
    model = BUILDERS[name](False)     # architecture; weights come from the checkpoint
    ck = torch.load(MODEL_DIR / FOLDERS[name] / "best.pth",
                    map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(DEVICE).eval()


def train_torch(name, build_fn, init_fn=None):
    out_dir = MODEL_DIR / FOLDERS[name]
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_fn().to(DEVICE)
    init_report = None
    if init_fn is not None:
        init_report = init_fn(model)
        loaded, skipped = init_report
        print(f"{name} COCO init: loaded {sum(loaded.values())} tensors {loaded}")
        print(f"{name} COCO init: skipped {len(skipped)} tensors (shape mismatch)")
        for s in skipped:
            print("   ", s)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=TORCH_LR, weight_decay=1e-4)
    sched = make_scheduler(opt, TORCH_EPOCHS * len(TRAIN_LOADER))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_CUDA)

    best, bad, history = -1.0, 0, []
    for ep in range(1, TORCH_EPOCHS + 1):
        model.train()
        run, n = 0.0, 0
        pbar = tqdm(TRAIN_LOADER, desc=f"{name} train {ep}/{TORCH_EPOCHS}", leave=False)
        for imgs, tgts in pbar:
            imgs = [im.to(DEVICE) for im in imgs]
            tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_CUDA):
                loss = sum(model(imgs, tgts).values())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{run / n:.4f}", lr=f"{opt.param_groups[0]['lr']:.1e}")

        train_loss = run / max(n, 1)
        val_preds = predict_torch(model, ITEMS["valid"], desc=f"{name} val {ep}")
        val_ap50 = coco_eval(val_preds, ITEMS["valid"])["AP50"]
        history.append({"epoch": ep, "train_loss": train_loss, "val_COCO_AP50": val_ap50})
        print(f"{name} | epoch {ep}/{TORCH_EPOCHS} | train {train_loss:.4f} "
              f"| val COCO AP50 {val_ap50:.4f}")

        if val_ap50 > best:
            best, bad = val_ap50, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep,
                        "val_COCO_AP50": float(val_ap50),
                        "classes": TV_CLASS_NAMES}, out_dir / "best.pth")
        else:
            bad += 1
            if bad >= TORCH_PATIENCE:
                print(f"{name}: early stopping at epoch {ep}")
                break

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    del model
    torch.cuda.empty_cache()
    return {"best_val_COCO_AP50": best, "init": init_report}


def train_yolo(tag, weights):
    model = YOLO(weights)
    model.train(
        data=str(YOLO_YAML), epochs=YOLO_EPOCHS, imgsz=IMG_SIZE, batch=YOLO_BATCH,
        device=YOLO_DEVICE, workers=NUM_WORKERS, patience=YOLO_PATIENCE,
        project=str(RUN_DIR / "ultra_runs"), name=tag, exist_ok=True,
        seed=SEED, deterministic=True,
        optimizer="AdamW", lr0=1e-3, weight_decay=5e-4, cos_lr=True,
        warmup_epochs=2, amp=USE_CUDA,
        fliplr=0.5, flipud=0.5, mosaic=0.5, close_mosaic=5,
        fraction=YOLO_FRACTION, plots=True, verbose=True,
    )
    out = MODEL_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(model.trainer.best), out / "best.pt")  # Ultralytics fitness
    res_csv = Path(model.trainer.save_dir) / "results.csv"
    if res_csv.exists():
        shutil.copy2(res_csv, out / "training_results.csv")
    del model
    torch.cuda.empty_cache()
    return out / "best.pt"


YOLO_BEST = {}
banner("MODEL 1 — YOLO11s")
YOLO_BEST["YOLO11s"] = train_yolo("yolo_small", YOLO_WEIGHTS["YOLO11s"])
overall.update(1)

banner("MODEL 2 — YOLO11m")
YOLO_BEST["YOLO11m"] = train_yolo("yolo_medium", YOLO_WEIGHTS["YOLO11m"])
overall.update(1)

banner("MODEL 3 — Faster R-CNN ResNet50-FPN")
TRAIN_INFO = {"FasterRCNN": train_torch(
    "FasterRCNN", lambda: BUILDERS["FasterRCNN"](True))}
overall.update(1)

banner("MODEL 4 — VGG19 + ResNet50 fusion")
TRAIN_INFO["Fusion"] = train_torch(
    "Fusion",
    lambda: BUILDERS["Fusion"](True),
    init_fn=lambda m: init_from_coco(m, get_coco_state()),
)
overall.update(1)

# ---------------------------- INFERENCE ------------------------------


def predict_yolo(weights, items, desc):
    model = YOLO(str(weights))
    paths = [it["image_path"] for it in items]
    out = []
    for i in tqdm(range(0, len(paths), 8), desc=desc, leave=False):
        results = model.predict(source=paths[i:i + 8], imgsz=IMG_SIZE,
                                conf=CONF_THRESHOLD, max_det=MAX_DET,
                                device=YOLO_DEVICE, verbose=False)
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                out.append(empty_pred())
            else:
                out.append(finalize({"boxes": r.boxes.xyxy,
                                     "scores": r.boxes.conf,
                                     "labels": r.boxes.cls}))
    del model
    torch.cuda.empty_cache()
    return out


MODEL_ORDER = ["YOLO11s", "YOLO11m", "FasterRCNN", "Fusion"]


def run_model(name, items, desc):
    if name in YOLO_BEST:
        return predict_yolo(YOLO_BEST[name], items, desc)
    model = load_torch(name)
    preds = predict_torch(model, items, desc)
    del model
    torch.cuda.empty_cache()
    return preds


# ------------------------- BASE PREDICTIONS --------------------------

banner("Base-model predictions and validation thresholds")
PRED = {"valid": {}, "test": {}}
for name in MODEL_ORDER:
    PRED["valid"][name] = run_model(name, ITEMS["valid"], f"{name} valid")
    PRED["test"][name] = run_model(name, ITEMS["test"], f"{name} test")

BASE_GRID = np.round(np.arange(0.01, 0.96, 0.01), 2)
base_thr = {}
for name in MODEL_ORDER:
    base_thr[name] = tune_threshold(PRED["valid"][name], GT["valid"],
                                    BASE_GRID, desc=f"Tune {name}")
    print(f"{name}: validation-tuned threshold = {base_thr[name]:.2f}")
overall.update(1)

# ------------------------- STACKING CANDIDATES -----------------------


def one_to_one_labels(B, S, L, gb, gl):
    """
    Score-ordered one-to-one matching within an image. The highest-scoring
    candidate of a class that overlaps a GT box at IoU >= 0.5 is positive;
    its duplicates are negative.
    """
    N = len(S)
    y = np.zeros(N, dtype=np.int64)
    if N == 0 or len(gb) == 0:
        return y
    iou = box_iou(B, gb).numpy()
    same = (L[:, None] == gl[None, :]).numpy()
    iou = np.where(same, iou, 0.0)
    used = np.zeros(len(gb), dtype=bool)
    for k in np.argsort(-S.numpy(), kind="stable"):
        row = np.where(used, -1.0, iou[k])
        j = int(row.argmax())
        if row[j] >= IOU_THRESHOLD:
            used[j] = True
            y[k] = 1
    return y


def build_stack_table(preds_by_model, items, gts):
    """
    One row per raw detection from every base model.
    Features: own score and model one-hot, per-model best matching score
    (same class, IoU >= 0.5), agreement count, mean and max agreeing score,
    class one-hot, normalised geometry.
    """
    names = list(preds_by_model)
    M = len(names)
    Xs, ys, img_ids, boxes_all, labels_all, scores_all = [], [], [], [], [], []

    for i, it in enumerate(tqdm(items, desc="Stack features", leave=False)):
        B, S, L, Mi = [], [], [], []
        for m, n in enumerate(names):
            p = preds_by_model[n][i]
            B.append(p["boxes"].float())
            S.append(p["scores"].float())
            L.append(p["labels"].long())
            Mi.append(torch.full((len(p["scores"]),), m, dtype=torch.long))
        B, S, L, Mi = torch.cat(B), torch.cat(S), torch.cat(L), torch.cat(Mi)
        N = len(S)
        if N == 0:
            continue

        same = (L[:, None] == L[None, :]) & (box_iou(B, B) >= IOU_THRESHOLD)
        msc = torch.zeros(N, M)
        zero = torch.zeros((), dtype=S.dtype)
        for m in range(M):
            sel = Mi == m
            if sel.any():
                msc[:, m] = torch.where(same[:, sel], S[sel].unsqueeze(0), zero).max(1).values

        hit = (msc > 0).float()
        n_ag = hit.sum(1)
        mean_s = msc.sum(1) / n_ag.clamp(min=1)
        max_s = msc.max(1).values
        own = F.one_hot(Mi, M).float()
        cls_oh = F.one_hot(L, NUM_CLASSES).float()

        W, H = items[i]["width"], items[i]["height"]
        x1, y1, x2, y2 = B.unbind(1)
        bw = (x2 - x1).clamp(min=1.0) / W
        bh = (y2 - y1).clamp(min=1.0) / H
        geom = torch.stack([(x1 + x2) / (2 * W), (y1 + y2) / (2 * H),
                            bw, bh, bw * bh, torch.log(bw / bh)], dim=1)

        X = torch.cat([S[:, None], own, msc, hit, n_ag[:, None], mean_s[:, None],
                       max_s[:, None], cls_oh, geom], dim=1)
        y = one_to_one_labels(B, S, L, gts[i]["boxes"], gts[i]["labels"])

        Xs.append(X.numpy())
        ys.append(y)
        img_ids.append(np.full(N, i, dtype=np.int64))
        boxes_all.append(B)
        labels_all.append(L)
        scores_all.append(S)

    if not Xs:
        raise RuntimeError("No candidates produced for stacking.")
    return {"X": np.vstack(Xs), "y": np.concatenate(ys),
            "img": np.concatenate(img_ids), "boxes": torch.cat(boxes_all),
            "labels": torch.cat(labels_all), "scores": torch.cat(scores_all)}


def stacked_predictions(table, probs, n_images, min_score):
    """
    Class-wise NMS on stacker probabilities, keeping rows >= min_score.
    Call with min_score=CONF_THRESHOLD to get the full ranked output (for AP).
    Thresholding this output afterwards gives the same result as thresholding
    first, because NMS keeps higher scores first.
    """
    out, img = [], table["img"]
    for i in range(n_images):
        idx = np.where((img == i) & (probs >= min_score))[0]
        if len(idx) == 0:
            out.append(empty_pred())
            continue
        it_ = torch.as_tensor(idx, dtype=torch.long)
        b = table["boxes"][it_]
        s = torch.as_tensor(probs[idx], dtype=torch.float32)
        l = table["labels"][it_]
        keep = batched_nms(b, s, l, NMS_IOU)
        out.append(finalize({"boxes": b[keep], "scores": s[keep], "labels": l[keep]}))
    return out


banner("Building stacking candidates")
VAL_TABLE = build_stack_table({n: PRED["valid"][n] for n in MODEL_ORDER},
                              ITEMS["valid"], GT["valid"])
TEST_TABLE = build_stack_table({n: PRED["test"][n] for n in MODEL_ORDER},
                               ITEMS["test"], GT["test"])
print("Validation candidates:", len(VAL_TABLE["y"]),
      "| one-to-one positives:", int(VAL_TABLE["y"].sum()))
print("Test candidates:", len(TEST_TABLE["y"]),
      "| one-to-one positives:", int(TEST_TABLE["y"].sum()))
if int(VAL_TABLE["y"].sum()) < 5:
    raise RuntimeError("Too few validation positives to train a stacker.")

# ------------------------- META-LEARNER -----------------------------


def meta_protos():
    return {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=SEED)),
        ]),
        "hist_gbm": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, class_weight="balanced", random_state=SEED,
        ),
    }


def oof_proba(proto, X, y, groups, max_splits=5):
    """
    Grouped, stratified out-of-fold probabilities. Each image stays in one
    fold. A training fold with one class falls back to the prior and is
    recorded, so the cause is visible in run_config.json.
    """
    pos_groups = len(np.unique(groups[y == 1]))
    k = min(max_splits, pos_groups)
    if k < 2:
        raise RuntimeError(f"Grouped CV needs at least 2 images with positives; got {pos_groups}")

    oof = np.zeros(len(y))
    diag = []
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    for f, (tr, te) in enumerate(splitter.split(X, y, groups)):
        info = {"fold": f, "train_pos": int(y[tr].sum()), "train_neg": int((y[tr] == 0).sum()),
                "test_pos": int(y[te].sum()), "test_neg": int((y[te] == 0).sum())}
        info["degenerate_train"] = len(np.unique(y[tr])) < 2
        info["degenerate_test"] = len(np.unique(y[te])) < 2
        if info["degenerate_train"]:
            oof[te] = y[tr].mean()
        else:
            m = clone(proto).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        diag.append(info)
    return oof, diag


X_v, y_v, g_v = VAL_TABLE["X"], VAL_TABLE["y"], VAL_TABLE["img"]
oof_probs, oof_ap, oof_diag = {}, {}, {}
for name, proto in meta_protos().items():
    print(f"Meta-learner {name}: grouped stratified out-of-fold ...")
    oof_probs[name], oof_diag[name] = oof_proba(proto, X_v, y_v, g_v)
    oof_ap[name] = float(average_precision_score(y_v, oof_probs[name]))
    bad_folds = [d for d in oof_diag[name] if d["degenerate_train"]]
    print(f"  OOF average precision = {oof_ap[name]:.4f}"
          + (f" | {len(bad_folds)} degenerate training folds" if bad_folds else ""))

best_meta = max(oof_ap, key=oof_ap.get)
print("Selected meta-learner:", best_meta)

# Threshold tuned on OOF validation predictions
oof_all = stacked_predictions(VAL_TABLE, oof_probs[best_meta], len(ITEMS["valid"]), CONF_THRESHOLD)
cache_v = prepare(oof_all, GT["valid"])
tp_v = {c: tp_flags(cache_v[c], IOU_THRESHOLD) for c in cache_v}
STACK_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
stack_thr, best_f1 = None, -1.0
for t in tqdm(STACK_GRID, desc="Stacker threshold", leave=False):
    f1 = operating_metrics(cache_v, tp_v, float(t))["f1"]
    if f1 > best_f1:
        best_f1, stack_thr = f1, float(t)
print(f"Stacker threshold (OOF, validation): {stack_thr:.2f} (F1 {best_f1:.4f})")

final_meta = clone(meta_protos()[best_meta]).fit(X_v, y_v)
joblib.dump({"model": final_meta, "name": best_meta, "threshold": stack_thr,
             "base_models": MODEL_ORDER, "classes": CLASS_NAMES},
            MODEL_DIR / "stacking_meta_model.pkl")

test_probs = final_meta.predict_proba(TEST_TABLE["X"])[:, 1]
STACK_TEST_ALL = stacked_predictions(TEST_TABLE, test_probs, len(ITEMS["test"]), CONF_THRESHOLD)
STACK_VAL_ALL = oof_all
overall.update(1)

# ---------------------------- FINAL EVALUATION -----------------------

banner("FINAL EVALUATION (test scored once per run)")
flag = RUN_DIR / "TEST_SCORED.flag"
if flag.exists():
    raise RuntimeError("Test already scored in this run. Do not re-score after tuning.")
flag.write_text(datetime.now().isoformat())

STACK_NAME = f"Stacking_{best_meta}"
TEST_ALL = {**PRED["test"], STACK_NAME: STACK_TEST_ALL}
VAL_ALL = {**PRED["valid"], STACK_NAME: STACK_VAL_ALL}
THR = {**base_thr, STACK_NAME: stack_thr}
GT_TEST_IMGS = ITEMS["test"]
GT_VAL_IMGS = ITEMS["valid"]

test_rows, val_rows, class_rows = [], [], []
for name in MODEL_ORDER + [STACK_NAME]:
    op_t = eval_operating(TEST_ALL[name], GT["test"], THR[name])
    cc_t = coco_eval(TEST_ALL[name], GT_TEST_IMGS)
    row = {"Model": name, "threshold": THR[name],
           "precision": op_t["precision"], "recall": op_t["recall"], "f1": op_t["f1"],
           "COCO_AP50": cc_t["AP50"], "COCO_AP50_95": cc_t["AP50_95"]}
    if name in YOLO_BEST:
        row.update(yolo_val_check(YOLO_BEST[name]))
    test_rows.append(row)
    for cname, v in op_t["per_class"].items():
        class_rows.append({"Model": name, "Class": cname,
                           "COCO_AP50": cc_t["per_class_AP50"][cname], **v})

    op_v = eval_operating(VAL_ALL[name], GT["valid"], THR[name])
    cc_v = coco_eval(VAL_ALL[name], GT_VAL_IMGS)
    val_rows.append({"Model": name, "threshold": THR[name],
                     "precision": op_v["precision"], "recall": op_v["recall"],
                     "f1": op_v["f1"], "COCO_AP50": cc_v["AP50"],
                     "COCO_AP50_95": cc_v["AP50_95"],
                     "split": "valid (optimistic)"})

test_df = pd.DataFrame(test_rows)
val_df = pd.DataFrame(val_rows)
class_df = pd.DataFrame(class_rows)
print("\nTEST (final, thresholds fixed on validation):")
print(test_df.round(4).to_string(index=False))
print("\nVALIDATION (optimistic, reference only):")
print(val_df.round(4).to_string(index=False))

test_df.to_csv(RESULT_DIR / "test_model_comparison.csv", index=False)
val_df.to_csv(RESULT_DIR / "validation_metrics_optimistic.csv", index=False)
class_df.to_csv(RESULT_DIR / "test_per_class_metrics.csv", index=False)

for key, fname, title in [
    ("COCO_AP50", "test_coco_ap50.png", "Test COCO AP@0.50"),
    ("f1", "test_f1.png", "Test F1 (fixed thresholds)"),
]:
    plt.figure(figsize=(12, 6))
    plt.bar(test_df["Model"], test_df[key])
    plt.ylabel(key)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / fname, dpi=200)
    plt.close()


def save_predictions(preds, name, items, thr=None):
    rows = []
    for it, p in zip(items, preds):
        keep = (p["scores"] >= thr) if thr is not None else torch.ones(len(p["scores"]), dtype=torch.bool)
        rows.append({"image": it["image_path"], "detections": [
            {"box": [float(v) for v in b], "score": float(s),
             "class_id": int(l), "class_name": CLASS_NAMES[int(l)]}
            for b, s, l in zip(p["boxes"][keep], p["scores"][keep], p["labels"][keep])]})
    with open(PRED_DIR / f"{name}.json", "w") as f:
        json.dump(rows, f)


for name in MODEL_ORDER:
    save_predictions(PRED["test"][name], f"{name}_test_all_ranked", ITEMS["test"])
save_predictions(STACK_TEST_ALL, f"{STACK_NAME}_test_all_ranked", ITEMS["test"])
save_predictions(STACK_TEST_ALL, f"{STACK_NAME}_test_at_threshold", ITEMS["test"], thr=stack_thr)

for i in range(min(5, len(ITEMS["test"]))):
    p = STACK_TEST_ALL[i]
    keep = p["scores"] >= stack_thr
    draw_boxes(ITEMS["test"][i], p["boxes"][keep], p["labels"][keep], p["scores"][keep]).save(
        SAMPLE_DIR / f"{STACK_NAME}_sample_{i}.jpg")
overall.update(1)

# ---------------------------- DOCUMENTATION --------------------------

fusion_init = TRAIN_INFO["Fusion"]["init"]
init_loaded = fusion_init[0] if fusion_init else {}
init_skipped = fusion_init[1] if fusion_init else []

run_config = {
    "run_id": RUN_ID, "run_mode": RUN_MODE, "dataset_yaml": str(DATA_YAML),
    "classes": CLASS_NAMES,
    "split_sizes": {s: len(ITEMS[s]) for s in ITEMS},
    "label_audit": dict(AUDIT),
    "base_thresholds": base_thr, "stack_threshold": stack_thr,
    "meta_learner": best_meta, "meta_oof_AP": oof_ap,
    "grouped_cv_folds": oof_diag,
    "fusion_coco_init_loaded": init_loaded,
    "fusion_coco_init_skipped": len(init_skipped),
    "training": {k: (v["best_val_COCO_AP50"] if isinstance(v, dict) else v)
                 for k, v in TRAIN_INFO.items()},
    "config": {
        "seed": SEED, "image_size": IMG_SIZE, "max_det": MAX_DET,
        "conf_threshold": CONF_THRESHOLD, "iou_threshold": IOU_THRESHOLD,
        "nms_iou": NMS_IOU, "yolo_epochs": YOLO_EPOCHS, "yolo_batch": YOLO_BATCH,
        "torch_epochs": TORCH_EPOCHS, "torch_batch": TORCH_BATCH,
        "torch_lr": TORCH_LR,
    },
    "environment": {
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "gpu": torch.cuda.get_device_name(0) if USE_CUDA else "cpu",
    },
}
with open(RUN_DIR / "run_config.json", "w") as f:
    json.dump(run_config, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

readme = f"""PCBVision AI V5 — run {RUN_ID} ({RUN_MODE})
==========================================

PCB defect detection and localisation.

Dataset: {DATA_YAML}
Classes: {", ".join(CLASS_NAMES)}
Splits (as exported): train {len(ITEMS['train'])}, valid {len(ITEMS['valid'])}, test {len(ITEMS['test'])}

Models
  1. YOLO11s (Ultralytics)
  2. YOLO11m (Ultralytics)
  3. Faster R-CNN ResNet50-FPN, COCO-initialised, default FPN anchors
  4. VGG19 + ResNet50 fusion Faster R-CNN (custom, see below)
  5. Candidate-level stacker: {best_meta}, grouped out-of-fold tuning

Metric sources
  - AP / mAP: pycocotools COCOeval, maxDets [1,10,100], for every model.
    The stacker AP uses its full ranked output, not the thresholded output.
  - Precision / recall / F1: greedy matching at IoU 0.5 at a fixed threshold.
  - YOLO cross-check: Ultralytics val() on test. Reported in its own columns.

Checkpoint selection
  - Torchvision models: epoch with best validation COCO AP50.
  - YOLO models: Ultralytics best.pt (fitness = 0.1*mAP50 + 0.9*mAP50-95).

Stacking
  - Candidates are raw detections from all four base models.
  - Labels are one-to-one per image and class (highest score wins each GT box).
  - Meta-learner chosen by grouped, stratified out-of-fold AP on validation.
  - Stacker threshold chosen on out-of-fold validation predictions, then
    applied to the final stacker trained on all validation candidates.

Evaluation protocol
  - Thresholds are tuned on validation only.
  - Validation numbers are optimistic, because thresholds were tuned on them.
  - Test is scored once per run (TEST_SCORED.flag).

Custom fusion architecture
  - VGG19 features[:27] (through conv4_4 ReLU), stride 8, 512 ch.
    Resampled to the stride-16 grid of ResNet50 layer3, 1024 ch.
  - Each branch is projected to 256 ch, concatenated, and passed through two
    3x3 GroupNorm+ReLU convs.
  - Frozen: VGG19, ResNet50 conv1..layer2. Trainable: ResNet50 layer3,
    projections, fusion convs, and the RPN and box head.
  - BatchNorm is frozen (batch size 2), so the fusion convs use GroupNorm.
  - Anchors: 3 per location (sizes 16/32/64 px, aspect 1.0), matching the COCO RPN head shape.
  - COCO initialisation: {sum(init_loaded.values())} tensors loaded from the
    COCO RPN and box head. {len(init_skipped)} tensors skipped (shape mismatch).
    COCO's RPN was trained on FPN features, so this is a warm start only.
  - Confound: the baseline keeps default FPN anchors. The fusion model's
    anchors and feature map differ, so the two RPNs are not directly comparable.
  - This architecture is a research design, not a published model.

Checks before trusting results
  - audit/label_audit_log.csv: malformed labels, orphan labels, missing labels.
  - audit/near_duplicate_pairs.csv and leakage_summary.csv.
  - results/label_sanity_*.jpg: boxes align with defects.
  - run_config.json: degenerate CV folds, fusion init counts.

Research prototype, not a certified inspection system.
"""
with open(RUN_DIR / "README.md", "w") as f:
    f.write(readme)

with open(RUN_DIR / "environment.json", "w") as f:
    json.dump(run_config["environment"], f, indent=2)

# ---------------------------- SELECTIVE ZIP --------------------------

KEEP_TOP_FILES = {"README.md", "run_config.json", "environment.json"}
KEEP_MODEL_FILES = {"best.pt", "best.pth", "stacking_meta_model.pkl",
                    "training_history.csv", "training_results.csv"}
KEEP_EXT = {"results": {".csv", ".json", ".png", ".jpg"},
            "predictions": {".json"},
            "audit": {".csv", ".json"},
            "samples": {".jpg"}}


def include(path):
    rel = path.relative_to(RUN_DIR)
    if len(rel.parts) == 1:
        return rel.name in KEEP_TOP_FILES
    top = rel.parts[0]
    if top == "models":
        return path.name in KEEP_MODEL_FILES
    return top in KEEP_EXT and path.suffix.lower() in KEEP_EXT[top]


if ZIP_PATH.exists():
    ZIP_PATH.unlink()
included = []
with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fp in RUN_DIR.rglob("*"):
        if fp.is_file() and include(fp):
            zf.write(fp, arcname=fp.relative_to(RUN_DIR))
            included.append(fp)

overall.update(1)
overall.close()

banner("PCBVision AI V5 COMPLETE")
print("Run folder:", RUN_DIR)
print(f"Packaged {len(included)} files: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024**2:.1f} MB)")