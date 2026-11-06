"""Iterated self-distillation HeatmapRegressor recipe.

Trains a student with --teacher as its only teacher (train.py's --teacher:
the per-cell MSE on the student's own grid, HeatmapRegressor's
teacher_mse_weight), then makes that student the next teacher, for
--iterations rounds:

    teacher  ->  student 1  ->  student 2  ->  ...  ->  student n

Student 1 starts from HeatmapRegressor's usual initialization; every later
student starts from its teacher's weights (train.py's --init-from).

No structural or coarse teacher is used: they are passed as empty to
override train.py's defaults. Every student is built with
HeatmapRegressor's defaults (backbone included) on the first teacher's grid
(train.py's --grid-size), so every teacher shares its student's grid;
--grid-size overrides it.

Any argument not listed below is passed on to every train.py run
(e.g. --epochs 20 --augment --batch-size 8).

Example:
    python recipe_final_student.py --teacher checkpoints/20261031_164846/best --iterations 3 --epochs 20
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from train import build_parser as build_train_parser
from utils.teacher_heatmaps import teacher_grid_shape

TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"


def checkpoint_grid_size(checkpoint_dir):
    """The square logit grid size of a HeatmapRegressor checkpoint: from its
    precomputed teacher heatmaps' config if any, else from the checkpoint
    itself (patch-transformer models only), else None."""
    shape = teacher_grid_shape(checkpoint_dir)
    if shape is not None:
        return shape[0] if shape[0] == shape[1] else None
    checkpoint = torch.load(Path(checkpoint_dir) / "model.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("use_encoder_decoder", False):
        return None
    return checkpoint.get("grid_size")


def train_student(teacher, grid_size, run_dir, extra_args, init_from_teacher=False):
    """One train.py run distilling `teacher` (with `init_from_teacher`,
    starting from its weights); returns the student's best checkpoint dir."""
    command = [sys.executable, str(TRAIN_SCRIPT), "--use-heatmap-regressor", "--grid-size", str(grid_size),
               "--output-dir", str(run_dir), *extra_args,
               # after extra_args, so they win (argparse keeps the last value)
               "--teacher", str(teacher), "--teacher-structural", "", "--teacher-coarse", ""]
    if init_from_teacher:
        command += ["--init-from", str(teacher)]
    print(f"\n=== teacher {teacher}{' (student initialized from it)' if init_from_teacher else ''} ===\n{' '.join(command)}", flush=True)
    subprocess.run(command, check=True)
    # train.py saves to <output-dir>/<timestamp>/best
    runs = sorted(path for path in run_dir.glob("*/best") if path.is_dir())
    if not runs:
        raise RuntimeError(f"train.py saved no best checkpoint under {run_dir}")
    return runs[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    train_defaults = build_train_parser().parse_args([])
    parser.add_argument("--teacher", default=train_defaults.teacher,
                        help="First teacher's checkpoint dir (default: train.py's --teacher default)")
    parser.add_argument("--iterations", type=int, default=8, help="Number of students to train, each the next one's teacher")
    parser.add_argument("--grid-size", type=int, default=None, help="Students' grid size (default: the first teacher's)")
    parser.add_argument("--output-dir", default="checkpoints", help="Writes to <output-dir>/final_student_<timestamp>/iter_<i>/")
    args, extra_args = parser.parse_known_args()
    if not args.teacher:
        parser.error("--teacher is required (train.py has no default for it)")
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")

    grid_size = args.grid_size or checkpoint_grid_size(args.teacher)
    if grid_size is None:
        parser.error(f"can't tell {args.teacher}'s grid size; pass --grid-size")
    out_dir = Path(args.output_dir) / datetime.now().strftime("final_student_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.iterations} iterations on a {grid_size}x{grid_size} grid, writing to {out_dir}")

    teacher, students = args.teacher, []
    for iteration in range(1, args.iterations + 1):
        init_from_teacher = iteration > 1  # the first student is trained from scratch
        student = train_student(teacher, grid_size, out_dir / f"iter_{iteration}", extra_args, init_from_teacher)
        students.append({"iteration": iteration, "teacher": str(teacher), "checkpoint": str(student),
                         "initialized_from_teacher": init_from_teacher})
        # saved after every iteration, so a crash keeps what's done
        (out_dir / "recipe.json").write_text(json.dumps(
            {"first_teacher": args.teacher, "grid_size": grid_size, "train_args": extra_args, "students": students}, indent=2))
        teacher = student

    print(f"\nrecipe done; final student: {teacher} (summary: {out_dir / 'recipe.json'})")


if __name__ == "__main__":
    main()
