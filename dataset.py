import argparse
import bisect
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFile
from tqdm import tqdm
from transformers import AutoImageProcessor

DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"
RAW_DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "dataset"

class RoadSnowDataset(Dataset):
    """Images labeled by a `<label>_` filename prefix, regressed as a float.

    Each sample also carries the `history_len` images captured by the same
    camera immediately before it (looked up in `history_dir` by filename
    timestamp), oldest first, for models that use temporal context.
    """

    def __init__(self, split_dir, image_processor, history_dir=RAW_DATASET_DIR, history_len=10, debug_dir=None):
        self.image_processor = image_processor
        self.history_dir = Path(history_dir)
        self.history_len = history_len
        self._camera_index = {}

        self.debug_dir = Path(debug_dir) if debug_dir is not None else None
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        self.paths = []
        for path in sorted(Path(split_dir).iterdir()):
            if not path.is_file():
                continue
            try:
                Image.open(path).convert("RGB").load()
            except Exception as e:
                print(f"  skipping unreadable image {path}: {e}")
                continue
            self.paths.append(path)

    def __len__(self):
        return len(self.paths)

    def _camera_frames(self, camera):
        """Sorted (timestamp, path) list of every raw frame for `camera`, built
        once per camera and cached (filenames only, no image decoding)."""
        if camera not in self._camera_index:
            entries = []
            camera_dir = self.history_dir / camera
            if camera_dir.is_dir():
                for path in camera_dir.iterdir():
                    if not path.is_file():
                        continue
                    try:
                        _, timestamp = parse_camera_and_timestamp(path.name)
                    except ValueError:
                        continue
                    entries.append((timestamp, path))
                entries.sort(key=lambda entry: entry[0])
            self._camera_index[camera] = entries
        return self._camera_index[camera]

    def _load_image(self, path):
        image = Image.open(path).convert("RGB")
        return self.image_processor(image, return_tensors="pt")["pixel_values"][0]

    def _unnormalize(self, pixel_values):
        mean = torch.tensor(self.image_processor.image_mean).view(-1, 1, 1)
        std = torch.tensor(self.image_processor.image_std).view(-1, 1, 1)
        image = (pixel_values * std + mean).clamp(0, 1)
        return image.permute(1, 2, 0).numpy()

    def _save_debug_plot(self, path, history, current, label):
        frames = list(history) + [current]
        tags = [f"t-{len(history) - i}" for i in range(len(history))] + ["current"]

        fig, axes = plt.subplots(1, len(frames), figsize=(2 * len(frames), 2.5))
        for ax, frame, tag in zip(axes, frames, tags):
            ax.imshow(self._unnormalize(frame))
            ax.set_title(tag, fontsize=8)
            ax.axis("off")
        fig.suptitle(f"{path.stem}  label={label:.1f}")
        fig.tight_layout()

        out_path = self.debug_dir / f"{path.stem}.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"  debug: saved {out_path}")

    def _history_images(self, camera, timestamp, step=3):
        """Returns a chronological list of (timestamp, pixel_values) for up to
        `history_len` frames, each `step` frames apart, before `timestamp`."""
        entries = self._camera_frames(camera)
        timestamps = [entry[0] for entry in entries]
        end = bisect.bisect_left(timestamps, timestamp)

        history = []
        i = end - step
        while i >= 0 and len(history) < self.history_len:
            frame_timestamp, frame_path = entries[i]
            try:
                history.append((frame_timestamp, self._load_image(frame_path)))
            except Exception as e:
                print(f"  skipping unreadable history image {frame_path}: {e}")
            i -= step
        history.reverse()
        return history

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = float(path.name.split("_", 1)[0])
        camera, timestamp = parse_camera_and_timestamp(path.name)

        pixel_values = self._load_image(path)

        history = self._history_images(camera, timestamp)
        if not history:
            history = [(timestamp, pixel_values)]
        while len(history) < self.history_len:
            history.insert(0, history[0])

        history_timestamps = [t for t, _ in history]
        history_frames = [frame for _, frame in history]

        if self.debug_dir is not None:
            self._save_debug_plot(path, history_frames, pixel_values, label)

        history_pixel_values = torch.stack(history_frames)
        timestamps = torch.tensor(history_timestamps + [timestamp], dtype=torch.float64)

        return pixel_values, history_pixel_values, timestamps, torch.tensor(label, dtype=torch.float32)


def parse_camera_and_timestamp(filename):
    """`<label..>_cam_<id>_<timestamp>.<ext>` -> (camera, timestamp), where
    `<label..>` is an arbitrary number of leading `_`-separated segments (e.g.
    `4_3_cam_...`). Also accepts filenames with no label prefix at all, i.e.
    `cam_<id>_<timestamp>.<ext>`."""
    stem = Path(filename).stem
    stem = stem[stem.index("cam"):]
    camera, timestamp = stem.rsplit("_", 1)
    return camera, int(timestamp)