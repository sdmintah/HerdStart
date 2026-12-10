"""The MmCows team's own trained camera models: cow finder, behaviour reader and cow identifier.

We do not train anything. The weights are the dataset's (trained_models.zip on Hugging Face,
unpacked into data/models/) and they are used the way the team's pipeline uses them
(github.com/neis-lab/mmcows, benchmarks/1_behavior_cls/rgb):

1. a YOLOv8 cow detector finds every cow in a full 4480x2800 camera frame (640 px input);
2. each cow's box is cut out, shrunk onto a black 224x224 square and read by an EfficientNet-B0
   behaviour classifier (walking, standing, eating head up, eating head down, licking, drinking,
   lying);
3. the same cut is read by a cow-number classifier (16 cows): the lying-cow one if the behaviour
   reads lying, otherwise the standing-cow one.

Each model comes in five versions (folds), each trained on a different part of 25 July, the one
hand-labelled day. When we check the models on 25 July we use, for every moment, the version that
never saw that part of the day (heldout_fold), so the check is fair. On every other day all five
versions vote: their probabilities are averaged.

    from camera_models import CowVision
    vision = CowVision()
    cows = vision.read(frame)          # frame: PIL RGB image, a full camera frame
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data" / "models"
FOLDS = [f"fold_{k}" for k in range(1, 6)]
# behaviour classes 1..7 of the dataset's annotation
BEHAVIOURS = ["walking", "standing", "eating, head up", "eating, head down", "licking",
              "drinking", "lying"]
# the classifiers were trained from folders named 1..16, which sort as text: 1, 10, 11, ..., 9
ID_ORDER = [int(c) for c in sorted(str(i) for i in range(1, 17))]
TO_COW = np.argsort(ID_ORDER)             # column j of the output -> cow ID_ORDER[j]
DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
KIND_DIR = {"behaviour": "behavior_classifier", "standing": "non-lying_cow_classifier",
            "lying": "lying_cow_classifier"}
NORM_KEY = {"behaviour": "behavior", "standing": "standing", "lying": "lying"}


def heldout_fold(ts: int) -> str:
    """The model version whose test part of 25 July contains this moment (never trained on it)."""
    cfg = json.loads((MODELS / "config_s2.json").read_text())
    t = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert("America/Chicago").tz_localize(None)
    for grp in ("group_1", "group_2"):
        for part, (a, b) in cfg[grp].items():
            if pd.Timestamp(a) <= t < pd.Timestamp(b):
                return next(f for f, s in cfg["folds"].items() if s["test"] == [part])
    return "fold_1"


def _pad224(img: Image.Image) -> Image.Image:
    """The team's resize: keep the shape, longest side 224, centred on black."""
    w, h = img.size
    r = 224 / max(w, h)
    img = img.resize((max(1, int(w * r)), max(1, int(h * r))))
    out = Image.new("RGB", (224, 224))
    out.paste(img, ((224 - img.size[0]) // 2, (224 - img.size[1]) // 2))
    return out


def _effnet(n: int, path: Path) -> nn.Module:
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    sd = torch.load(path, map_location="cpu")
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    return m.eval().to(DEVICE)


class CowVision:
    def __init__(self, folds=FOLDS, detector_fold: str = "fold_1"):
        self.folds, self.detector_fold = list(folds), detector_fold
        self.norm = json.loads((MODELS / "norm_params.json").read_text())
        self._det, self._cls = {}, {}

    def detector(self, fold: str):
        if fold not in self._det:
            from ultralytics import YOLO
            self._det[fold] = YOLO(str(MODELS / "cow_detector" / f"yolov8_{fold}.pt"))
        return self._det[fold]

    def classifier(self, kind: str, fold: str):
        key = (kind, fold)
        if key not in self._cls:
            n = 7 if kind == "behaviour" else 16
            m = _effnet(n, MODELS / KIND_DIR[kind] / f"best_model_{fold}.pt")
            p = self.norm[NORM_KEY[kind]][fold]
            mean = torch.tensor(p["mean"], device=DEVICE).view(1, 3, 1, 1)
            std = torch.tensor(p["std_dev"], device=DEVICE).view(1, 3, 1, 1)
            self._cls[key] = (m, mean, std)
        return self._cls[key]

    @torch.no_grad()
    def _probs(self, kind: str, x: torch.Tensor, folds: list) -> np.ndarray:
        out = 0
        for f in folds:
            m, mean, std = self.classifier(kind, f)
            out = out + torch.softmax(m((x - mean) / std), 1)
        return (out / len(folds)).cpu().numpy()

    def read_boxes(self, img: Image.Image, boxes_px: np.ndarray, fold: str | None = None) -> dict:
        """Behaviour and cow number for given boxes (x0, y0, x1, y1 in pixels)."""
        folds = [fold] if fold else self.folds
        if len(boxes_px) == 0:
            return {"beh_p": np.zeros((0, 7)), "id_p": np.zeros((0, 16)), "lying": np.zeros(0, bool)}
        crops = [_pad224(img.crop(tuple(int(v) for v in b))) for b in boxes_px]
        x = torch.stack([TF.to_tensor(c) for c in crops]).to(DEVICE)
        beh = self._probs("behaviour", x, folds)
        lying = beh.argmax(1) == 6
        idp = np.where(lying[:, None], self._probs("lying", x, folds),
                       self._probs("standing", x, folds))
        return {"beh_p": beh, "id_p": idp[:, TO_COW], "lying": lying}

    def read(self, img: Image.Image, fold: str | None = None, conf: float = 0.25) -> list:
        """Every cow the detector finds in a full frame, with behaviour and cow number.

        fold: use only that model version (fair check on 25 July); None = five-version vote.
        Returns dicts with box (x0, y0, x1, y1, 0-1 units), det (detector confidence),
        behaviour (1-7), beh_conf, cow (1-16), id_conf, id_p (probability for cows 1..16).
        """
        det = self.detector(fold or self.detector_fold)
        r = det.predict(img, imgsz=640, conf=conf, device=DEVICE, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        dconf = r.boxes.conf.cpu().numpy()
        res = self.read_boxes(img, xyxy, fold)
        W, H = img.size
        out = []
        for i in range(len(xyxy)):
            b, p = res["beh_p"][i], res["id_p"][i]
            out.append({"box": [float(xyxy[i, 0] / W), float(xyxy[i, 1] / H),
                                float(xyxy[i, 2] / W), float(xyxy[i, 3] / H)],
                        "det": float(dconf[i]),
                        "behaviour": int(b.argmax()) + 1, "beh_conf": float(b.max()),
                        "cow": int(p.argmax()) + 1, "id_conf": float(p.max()),
                        "id_p": [round(float(v), 4) for v in p]})
        return out


def find_her(cows: list, number: int, tag_pt=None, min_conf: float = 0.6, slack: float = 0.15):
    """The found cow that is her: reads as her number and, if tag_pt is given (0-1 units), has
    her location tag on her (inside her box widened by `slack`). None if no found cow qualifies."""
    best = None
    for d in cows:
        if d["cow"] != number or d["id_conf"] < min_conf:
            continue
        if tag_pt is not None:
            x0, y0, x1, y1 = d["box"]
            w, h = x1 - x0, y1 - y0
            if not (x0 - slack * w <= tag_pt[0] <= x1 + slack * w
                    and y0 - slack * h <= tag_pt[1] <= y1 + slack * h):
                continue
        if best is None or d["id_conf"] > best["id_conf"]:
            best = d
    return best


# plain words for the page. A single still cannot tell walking from standing (on 25 July, a cow
# the model called walking was really standing two times in three), so both are "on her feet"
# and the location tag says whether she was moving. The two eating classes are merged.
PLAIN = {1: "on her feet", 2: "on her feet", 3: "eating", 4: "eating", 5: "licking",
         6: "drinking", 7: "lying down"}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
