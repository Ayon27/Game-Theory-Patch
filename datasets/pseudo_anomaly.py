"""
Pseudo-Anomaly Generators
=========================
fgaware (default): foreground-aware generator following the behaviour described in
    PatchGuard (Nafez et al., CVPR 2025, Sec. 5.1 / App. B) -- independently implemented:
    * severity level ~ {light, medium, heavy} with p = (0.2, 0.2, 0.6)
    * colour jitter always applied, plus 0..n level-dependent hard augmentations
      (blur, elastic, swirl, JPEG, torn lines, fractal-noise blotch, random erasing)
    * patch copied from a foreground location, rotated by U(-90, 90) degrees with an
      alpha mask, and pasted at another foreground location (both rectangles must lie
      inside the dilated foreground mask)
    * ground-truth mask = the pasted alpha region
    No per-pixel i.i.d. noise is added (it resembles an L_inf perturbation and gives the
    detector a shortcut).

legacy: the pre-fix generator (axis-aligned rectangle, 'medium' level only, additive
    uniform pixel noise), kept for ablations.
"""

import io
import random

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
from torchvision import transforms

# Patch side-length bounds (min, max) in pixels at 224x224.
BOUNDS = {
    "mvtec": {
        "toothbrush": (14, 39), "cable": (14, 65), "screw": (9, 35), "transistor": (14, 86),
        "capsule": (14, 39), "bottle": (14, 65), "hazelnut": (14, 65), "metal_nut": (14, 65),
        "pill": (14, 39), "zipper": (14, 65), "wood": (14, 86), "carpet": (14, 86),
        "grid": (14, 86), "leather": (14, 86), "tile": (14, 86),
    },
    "visa": {
        "candle": (14, 86), "capsules": (6, 86), "cashew": (10, 86), "chewinggum": (14, 86),
        "fryum": (6, 15), "macaroni1": (14, 86), "macaroni2": (14, 86), "pcb1": (14, 86),
        "pcb2": (14, 86), "pcb3": (14, 86), "pcb4": (14, 86), "pipe_fryum": (14, 86),
    },
}
LEGACY_BOUNDS_OVERRIDE = {("visa", "capsules"): (4, 25)}


# ─────────────────────────────── Augmentations ───────────────────────────────

class HardAugmentations:
    LEVELS = ("light", "medium", "heavy")
    LEVEL_P = (0.2, 0.2, 0.6)
    MAX_N = {"light": 1, "medium": 2, "heavy": 4}

    RANGES = {
        "jitter": {"light": 0.1, "medium": 0.4, "heavy": 0.9},
        "hue": {"light": 0.1, "medium": 0.3, "heavy": 0.5},
        "elastic": {"light": (10, 20), "medium": (20, 40), "heavy": (40, 100)},
        "lines": {"light": (1, 3), "medium": (5, 10), "heavy": (10, 20)},
        "noise_thr": {"light": (0.75, 0.9), "medium": (0.6, 0.75), "heavy": (0.5, 0.6)},
        "swirl": {"light": (0.5, 1.0), "medium": (1.0, 1.5), "heavy": (1.5, 2.0)},
        "erase": {"light": (0.01, 0.05), "medium": (0.05, 0.1), "heavy": (0.1, 0.2)},
        "erase_n": {"light": (1, 2), "medium": (2, 3), "heavy": (3, 5)},
        "blur": {"light": (0.2, 0.5), "medium": (0.8, 1.5), "heavy": (2.0, 3.0)},
        "jpeg": {"light": (30, 50), "medium": (20, 30), "heavy": (1, 20)},
    }

    def __init__(self, rng: np.random.RandomState):
        self.rng = rng
        self.pool = {
            "light": [self.blur, self.elastic, self.swirl],
            "medium": [self.blur, self.swirl, self.jpeg, self.elastic],
            "heavy": [self.elastic, self.torn_lines, self.jpeg, self.noise_blotch, self.swirl, self.erase, self.blur],
        }

    def _u(self, lo_hi):
        return float(self.rng.uniform(*lo_hi))

    def color(self, img, level):
        j = self.RANGES["jitter"][level]
        t = transforms.ColorJitter(brightness=j, contrast=j, saturation=j, hue=self.RANGES["hue"][level])
        return np.array(t(Image.fromarray(img)))

    def blur(self, img, level):
        r = self._u(self.RANGES["blur"][level])
        return np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=r)))

    def elastic(self, img, level):
        alpha = self._u(self.RANGES["elastic"][level])
        h, w = img.shape[:2]
        dx = gaussian_filter(self.rng.rand(h, w) * 2 - 1, 3.0, mode="reflect") * alpha
        dy = gaussian_filter(self.rng.rand(h, w) * 2 - 1, 3.0, mode="reflect") * alpha
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        idx = (y + dy).ravel(), (x + dx).ravel()
        out = np.empty_like(img)
        for c in range(img.shape[2]):
            out[..., c] = map_coordinates(img[..., c], idx, order=1, mode="reflect").reshape(h, w)
        return out

    def swirl(self, img, level):
        strength = self._u(self.RANGES["swirl"][level])
        h, w = img.shape[:2]
        cy, cx = h / 2.0, w / 2.0
        y, x = np.indices((h, w), dtype=np.float32)
        x, y = x - cx, y - cy
        r = np.sqrt(x ** 2 + y ** 2)
        ang = strength * np.exp(-r ** 2 / (2 * max(min(h, w) / 3.0, 1.0) ** 2))
        mx = np.clip(cx + x * np.cos(ang) - y * np.sin(ang), 0, w - 1).astype(np.float32)
        my = np.clip(cy + x * np.sin(ang) + y * np.cos(ang), 0, h - 1).astype(np.float32)
        return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR)

    def jpeg(self, img, level):
        q = int(self.rng.randint(*self.RANGES["jpeg"][level]))
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=max(q, 1))
        return np.array(Image.open(buf).convert("RGB"))

    def torn_lines(self, img, level):
        out = img.copy()
        h, w = out.shape[:2]
        for _ in range(int(self.rng.randint(*self.RANGES["lines"][level]))):
            p1 = (int(self.rng.randint(0, w)), int(self.rng.randint(0, h)))
            p2 = (int(self.rng.randint(0, w)), int(self.rng.randint(0, h)))
            colour = [int(self.rng.choice([0, 255])) for _ in range(3)]
            cv2.line(out, p1, p2, colour, thickness=1)
        return out

    def _fractal_noise(self, h, w, octaves=4):
        acc = np.zeros((h, w), np.float32)
        amp, total = 1.0, 0.0
        for o in range(octaves):
            gh, gw = max(2, h >> (4 - min(o, 3))), max(2, w >> (4 - min(o, 3)))
            acc += amp * cv2.resize(self.rng.rand(gh, gw).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            total += amp
            amp *= 0.5
        acc /= total
        return (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)

    def noise_blotch(self, img, level):
        out = img.copy()
        thr = self._u(self.RANGES["noise_thr"][level])
        m = self._fractal_noise(*img.shape[:2]) > thr
        out[m] = self.rng.randint(0, 256, 3)
        return out

    def erase(self, img, level):
        out = img.copy()
        h, w = out.shape[:2]
        ratio = self._u(self.RANGES["erase"][level])
        for _ in range(int(self.rng.randint(*self.RANGES["erase_n"][level]))):
            area = ratio * h * w
            aspect = self.rng.uniform(0.3, 3.3)
            eh = max(1, int(np.sqrt(area / aspect)))
            ew = max(1, int(aspect * eh))
            y0 = int(self.rng.randint(0, max(1, h - eh + 1)))
            x0 = int(self.rng.randint(0, max(1, w - ew + 1)))
            out[y0:y0 + eh, x0:x0 + ew] = self.rng.randint(0, 256, 3)
        return out

    def apply(self, patch: Image.Image) -> Image.Image:
        level = self.LEVELS[self.rng.choice(3, p=self.LEVEL_P)]
        img = np.array(patch)
        pool = self.pool[level]
        n = int(self.rng.randint(0, self.MAX_N[level] + 1))
        chosen = [pool[i] for i in self.rng.choice(len(pool), size=min(n, len(pool)), replace=False)]
        chosen.insert(int(self.rng.randint(0, len(chosen) + 1)), self.color)
        for fn in chosen:
            img = fn(img, level)
        return Image.fromarray(img)


# ─────────────────────────────── Generators ───────────────────────────────

class AnomalyGenerator:
    """Foreground-aware pseudo-anomaly generator (default)."""

    def __init__(self, dataset_name: str, class_name: str, seed: int = 42, max_tries: int = 100):
        self.dataset_name = dataset_name.lower()
        self.class_name = class_name.lower()
        self.lower, self.upper = BOUNDS.get(self.dataset_name, {}).get(self.class_name, (14, 86))
        self.rng = np.random.RandomState(seed)
        self.aug = HardAugmentations(self.rng)
        self.max_tries = max_tries
        self._kernel = np.ones((3, 3), np.uint8)

    def _fg(self, fg: torch.Tensor, h: int, w: int) -> np.ndarray:
        fg = fg.detach().cpu().squeeze()
        m = (fg.numpy() > 0.5).astype(np.uint8) if fg.dim() == 2 else np.ones((h, w), np.uint8)
        m = cv2.dilate(m, self._kernel, iterations=10)
        return m if m.sum() >= 10 else np.ones((h, w), np.uint8)

    def _place(self, fg: np.ndarray):
        h, w = fg.shape
        integral = cv2.integral(fg)  # (h+1, w+1)
        inside = lambda y, x, ph, pw: (integral[y + ph, x + pw] - integral[y, x + pw]  # noqa: E731
                                       - integral[y + ph, x] + integral[y, x]) == ph * pw
        coords = np.argwhere(fg > 0)
        upper = min(self.upper, h, w)
        for t in range(self.max_tries):
            ub = max(self.lower, int(upper * (0.97 ** t)))
            pw = int(self.rng.randint(self.lower, ub + 1))
            ph = int(self.rng.randint(self.lower, ub + 1))
            y1, x1 = coords[self.rng.randint(len(coords))]
            y2, x2 = coords[self.rng.randint(len(coords))]
            if y1 + ph > h or x1 + pw > w or y2 + ph > h or x2 + pw > w:
                continue
            if inside(y1, x1, ph, pw) and inside(y2, x2, ph, pw):
                return int(x1), int(y1), int(x2), int(y2), pw, ph
        s = min(self.lower, h, w)
        y1, x1 = coords[self.rng.randint(len(coords))]
        y2, x2 = coords[self.rng.randint(len(coords))]
        return (int(min(x1, w - s)), int(min(y1, h - s)), int(min(x2, w - s)), int(min(y2, h - s)), s, s)

    def __call__(self, imgs: torch.Tensor, foreground_masks: torch.Tensor):
        bs, _, h, w = imgs.shape
        out_imgs, out_masks = [], []
        for i in range(bs):
            img = transforms.ToPILImage()(imgs[i].detach().cpu().clamp(0, 1))
            fg = self._fg(foreground_masks[i], h, w)
            x1, y1, x2, y2, pw, ph = self._place(fg)
            patch = self.aug.apply(img.crop((x1, y1, x1 + pw, y1 + ph)))
            angle = float(self.rng.uniform(-90, 90))
            rgba = patch.convert("RGBA").rotate(angle, expand=True).resize((pw, ph), resample=Image.BICUBIC)
            alpha = (np.array(rgba.split()[-1]) > 127).astype(np.uint8) * 255
            alpha_img = Image.fromarray(alpha)
            aug = img.copy()
            aug.paste(rgba.convert("RGB"), (x2, y2), mask=alpha_img)
            mask = np.zeros((h, w), np.float32)
            mask[y2:y2 + ph, x2:x2 + pw] = alpha[:ph, :pw] / 255.0
            out_imgs.append(transforms.ToTensor()(aug))
            out_masks.append(torch.from_numpy(mask).unsqueeze(0))
        return torch.stack(out_imgs), torch.stack(out_masks)


class LegacyAnomalyGenerator:
    """Pre-fix generator (axis-aligned rectangle, medium level, additive uniform noise)."""

    def __init__(self, dataset_name: str, class_name: str, seed: int = 42):
        self.dataset_name = dataset_name.lower()
        self.class_name = class_name.lower()
        b = LEGACY_BOUNDS_OVERRIDE.get((self.dataset_name, self.class_name))
        self.lower_bound, self.upper_bound = b or BOUNDS.get(self.dataset_name, {}).get(self.class_name, (14, 86))

    @staticmethod
    def _augment(patch: Image.Image) -> Image.Image:
        img = np.array(patch)

        def blur(a):
            return cv2.GaussianBlur(a, (7, 7), 0)

        def swirl(a):
            hh, ww = a.shape[:2]
            y, x = np.mgrid[0:hh, 0:ww]
            xc, yc = x - ww // 2, y - hh // 2
            r = np.sqrt(xc ** 2 + yc ** 2)
            th = np.arctan2(yc, xc) + np.exp(-r / (ww / 2))
            mx = np.clip(ww // 2 + r * np.cos(th), 0, ww - 1).astype(np.float32)
            my = np.clip(hh // 2 + r * np.sin(th), 0, hh - 1).astype(np.float32)
            return cv2.remap(a, mx, my, cv2.INTER_LINEAR)

        def colour(a):
            d = np.random.uniform(-0.3 * 255, 0.3 * 255, size=a.shape)
            return np.clip(a.astype(np.float32) + d, 0, 255).astype(np.uint8)

        fns = [blur, swirl, colour]
        for fn in random.sample(fns, random.randint(1, 2)):
            img = fn(img)
        return Image.fromarray(img)

    def __call__(self, imgs: torch.Tensor, foreground_masks: torch.Tensor):
        bs, _, h, w = imgs.shape
        out_imgs, out_masks = [], []
        for i in range(bs):
            img_pil = transforms.ToPILImage()(imgs[i].cpu())
            fg = foreground_masks[i].cpu().squeeze()
            fg_np = fg.numpy() if fg.dim() == 2 else np.ones((h, w), dtype=np.float32)
            coords = np.column_stack(np.where(fg_np > 0.5))
            if len(coords) < 10:
                coords = np.column_stack(np.where(np.ones((h, w)) > 0))
            y1, x1 = coords[random.randint(0, len(coords) - 1)]
            pw = random.randint(self.lower_bound, max(self.lower_bound + 1, min(self.upper_bound, w - x1)))
            ph = random.randint(self.lower_bound, max(self.lower_bound + 1, min(self.upper_bound, h - y1)))
            pw, ph = max(4, min(pw, w - x1)), max(4, min(ph, h - y1))
            y2, x2 = coords[random.randint(0, len(coords) - 1)]
            x2, y2 = min(x2, w - pw), min(y2, h - ph)
            patch = self._augment(img_pil.crop((x1, y1, x1 + pw, y1 + ph)))
            aug = img_pil.copy()
            aug.paste(patch, (int(x2), int(y2)))
            mask = np.zeros((h, w), dtype=np.float32)
            mask[y2:y2 + ph, x2:x2 + pw] = 1.0
            out_imgs.append(transforms.ToTensor()(aug))
            out_masks.append(torch.from_numpy(mask).unsqueeze(0))
        return torch.stack(out_imgs), torch.stack(out_masks)


def make_anomaly_generator(kind: str, dataset_name: str, class_name: str, seed: int = 42):
    if kind == "legacy":
        return LegacyAnomalyGenerator(dataset_name, class_name, seed)
    if kind == "fgaware":
        return AnomalyGenerator(dataset_name, class_name, seed)
    raise ValueError(f"Unknown anomaly generator '{kind}'")
