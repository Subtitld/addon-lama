"""LaMa, filling a hole in one picture, on ONNX Runtime.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

LaMa (Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions", WACV 2022;
Apache-2.0) as Carve's ONNX export (lama_fp32.onnx, 512 x 512 in and out). It sees each frame on its
own, so it fills a hole well where it stays put and the background around it does too; on a moving
picture what it invents changes from frame to frame (ProPainter takes it from the other frames instead).

A hole is filled in squares cut around it: a square holding the hole and as much picture around it again,
scaled to 512 x 512. A long hole (a line of text) is filled a square at a time along it,
each square about three times the hole's height, so its letters are not shrunk away.
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np

MODEL = 'lama_fp32.onnx'
SIZE = 512            # LaMa sees a 512 x 512 picture
CONTEXT = 1.0         # picture around a hole, as much as its own size
MIN_SQUARE = 128      # pixels: the smallest square a hole is filled in
TALL = 3.0            # a long hole's squares: this many times its height


def models_folder() -> str:
    """The model's folder: in the frozen bundle, or the repository's models/; LAMA_MODELS overrides both."""
    override = os.environ.get('LAMA_MODELS')
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (getattr(sys, '_MEIPASS', ''), os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        if folder and os.path.isfile(os.path.join(folder, 'models', MODEL)):
            return os.path.join(folder, 'models')
    raise FileNotFoundError('the LaMa model is missing from the add-on')


def threads() -> int:
    """Threads for the graph: LAMA_THREADS, or up to 8."""
    try:
        wanted = int(os.environ.get('LAMA_THREADS') or 0)
    except ValueError:
        wanted = 0
    return wanted if wanted > 0 else max(1, min(8, os.cpu_count() or 1))


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize (pixel centres aligned, as OpenCV's INTER_LINEAR) of an h x w (x c) uint8 or float
    image, in numpy alone; area-averaged first where it shrinks by more than half."""
    h, w = image.shape[:2]
    if (w, h) == (width, height):
        return image
    kind = image.dtype
    values = image.astype(np.float32)
    flat = values.ndim == 2
    if flat:
        values = values[..., None]
    # Shrinking a lot: average whole blocks first, so nothing between the samples is lost.
    while values.shape[1] >= 2 * width and values.shape[0] >= 2 * height:
        hh, ww = values.shape[0] // 2 * 2, values.shape[1] // 2 * 2
        values = values[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, -1).mean(axis=(1, 3))
    h, w = values.shape[:2]

    def axis(size, new):
        at = np.clip((np.arange(new, dtype=np.float32) + 0.5) * (size / new) - 0.5, 0, size - 1)
        low = np.floor(at).astype(np.intp)
        return low, np.minimum(low + 1, size - 1), (at - low).astype(np.float32)

    y0, y1, wy = axis(h, height)
    x0, x1, wx = axis(w, width)
    top, bottom = values[y0], values[y1]
    rows = top + (bottom - top) * wy[:, None, None]
    left, right = rows[:, x0], rows[:, x1]
    out = left + (right - left) * wx[None, :, None]
    if flat:
        out = out[..., 0]
    if kind == np.uint8:
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return out.astype(kind)


class Engine:
    """The graph, loaded once."""

    def __init__(self, folder: str | None = None):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads()
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(os.path.join(folder or models_folder(), MODEL), options,
                                            providers=['CPUExecutionProvider'])
        self.lock = threading.Lock()

    def square(self, picture: np.ndarray, hole: np.ndarray) -> np.ndarray:
        """A 512 x 512 RGB picture with `hole` (512 x 512, true where to fill) filled."""
        image = picture.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        mask = hole.astype(np.float32)[None, None]
        image = image * (1.0 - mask)
        with self.lock:
            out = self.session.run(None, {'image': image, 'mask': mask})[0][0]
        if out.max() <= 2.0:     # an export that answers 0..1
            out = out * 255.0
        return np.clip(out.transpose(1, 2, 0) + 0.5, 0, 255).astype(np.uint8)


_engine = None
_engine_lock = threading.Lock()


def engine() -> Engine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


def squares(box, height, width):
    """The squares (x, y, side) a hole with bounding box `box` (left, top, right, bottom) is filled in."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    if w > 1.5 * h * TALL / 2:
        # A long hole: squares along it, each TALL times its height, overlapping by a quarter.
        side = int(min(max(MIN_SQUARE, h * TALL), height, width))
        step = max(1, int(side * 0.75))
        out = []
        x = left - (side - min(side, w)) // 2 if w < side else left - side // 8
        while True:
            out.append((x, (top + bottom) // 2 - side // 2, side))
            if x + side >= right + side // 8:
                break
            x += step
        return out
    side = int(max(MIN_SQUARE, max(w, h) * (1 + CONTEXT)))
    return [((left + right) // 2 - side // 2, (top + bottom) // 2 - side // 2, side)]


def fill(picture: np.ndarray, hole: np.ndarray, model: Engine | None = None) -> np.ndarray:
    """`picture` (H, W, 3 uint8) with `hole` (H, W uint8, 255 where to fill) filled in by LaMa."""
    model = model or engine()
    out = picture.copy()
    taken = hole >= 128
    rows, columns = np.nonzero(taken.any(axis=1))[0], np.nonzero(taken.any(axis=0))[0]
    if not len(rows):
        return out
    height, width = taken.shape
    box = (columns[0], rows[0], columns[-1] + 1, rows[-1] + 1)
    for x, y, side in squares(box, height, width):
        # Inside the picture, padded by its own edge where the square is larger than the picture.
        x = min(max(0, x), max(0, width - side))
        y = min(max(0, y), max(0, height - side))
        cut = out[y:y + side, x:x + side]
        part = taken[y:y + side, x:x + side]
        if not part.any():
            continue
        ch, cw = cut.shape[:2]
        if (ch, cw) != (side, side):
            cut = np.pad(cut, ((0, side - ch), (0, side - cw), (0, 0)), mode='edge')
            part = np.pad(part, ((0, side - ch), (0, side - cw)))
        small = resize(cut, SIZE, SIZE)
        small_hole = resize(part.astype(np.uint8) * 255, SIZE, SIZE) > 0
        filled = model.square(small, small_hole)
        back = resize(filled, side, side)[:ch, :cw]
        inside = part[:ch, :cw]
        region = out[y:y + ch, x:x + cw]
        region[inside] = back[inside]
        # What this square filled is the picture the next ones see.
        taken[y:y + ch, x:x + cw] &= ~inside
    return out
