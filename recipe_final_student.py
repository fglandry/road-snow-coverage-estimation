"""Iterated self-distillation HeatmapRegressor recipe.

Trains a student with --teacher as its only teacher (train.py's --teacher:
the per-cell MSE on the student's own grid, HeatmapRegressor's
teacher_mse_weight), then makes that student the next teacher, for
--iterations rounds:

    teacher  ->  student 1  ->  student 2  ->  ...  ->  student n

Every student starts from its teacher's weights (train.py's --init-from),
including the first one unless --first_student_trained_from_scratch is set
(then it starts from HeatmapRegressor's usual initialization).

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

from train import build_parser as build_train_parser, str_to_bool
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


def train_student(teacher, grid_size, run_dir, extra_args, init_from_teacher=False, teacher_mse_decay=False,
                  teacher_mse_floor=0.0, teacher_mse_hold_cosine=None, teacher_trust_tau=None, batch_size=None):
    """One train.py run distilling `teacher` (with `init_from_teacher`,
    starting from its weights); returns the student's best checkpoint dir."""
    command = [sys.executable, str(TRAIN_SCRIPT), "--use-heatmap-regressor", "--grid-size", str(grid_size),
               "--output-dir", str(run_dir), *extra_args,
               # after extra_args, so they win (argparse keeps the last value)
               "--teacher", str(teacher), "--teacher-structural", "", "--teacher-coarse", ""]
    if batch_size is not None:
        command += ["--batch-size", str(batch_size)]
    if init_from_teacher:
        command += ["--init-from", str(teacher)]
    if teacher_mse_decay:
        command += ["--teacher-mse-decay", "--teacher-mse-floor", str(teacher_mse_floor)]
        if teacher_mse_hold_cosine is not None:
            command += ["--teacher-mse-hold-cosine", str(teacher_mse_hold_cosine)]
    if teacher_trust_tau is not None:
        command += ["--teacher-trust-tau", str(teacher_trust_tau)]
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
    parser.add_argument("--iterations", type=int, default=1, help="Number of students to train, each the next one's teacher")
    parser.add_argument("--grid-size", type=int, default=None, help="Students' grid size (default: the first teacher's)")
    parser.add_argument("--first_student_trained_from_scratch", default=False,
                        help="Train the first student from HeatmapRegressor's usual initialization instead of the first teacher's weights "
                             "(later students always start from their teacher's)")
    parser.add_argument("--teacher-mse-decay", type=str_to_bool, default=True,
                        help="In every iteration, decay teacher_mse_weight linearly from its configured value (1 by default) to 0 over the epochs (train.py's --teacher-mse-decay)")
    parser.add_argument("--teacher-mse-floor", type=float, default=0.1,
                        help="With --teacher-mse-decay, the teacher_mse_weight reached at the last epoch instead of 0 (train.py's --teacher-mse-floor)")
    parser.add_argument("--teacher-mse-hold-cosine", type=float, default=None,
                        help="With --teacher-mse-decay: hold teacher_mse_weight for this fraction of the epochs (e.g. 0.25), then decay it "
                             "to --teacher-mse-floor along a cosine instead of linearly (train.py's --teacher-mse-hold-cosine)")
    parser.add_argument("--teacher-trust-tau", type=float, default=1,
                        help="Trust the teacher less on images where it's wrong: scales each image's teacher term by "
                             "exp(-|teacher road average - label| / tau), tau in snow-level units, e.g. 2 (default: all images weighted equally)")
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Batch size of every student's train.py run (default 2, the batch size used at 224x224); overrides any --batch-size passed on to train.py")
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
        # every student starts from its teacher, except the first with --first_student_trained_from_scratch
        init_from_teacher = iteration > 1 or not args.first_student_trained_from_scratch
        student = train_student(teacher, grid_size, out_dir / f"iter_{iteration}", extra_args, init_from_teacher,
                                args.teacher_mse_decay, args.teacher_mse_floor, args.teacher_mse_hold_cosine,
                                args.teacher_trust_tau, args.batch_size)
        students.append({"iteration": iteration, "teacher": str(teacher), "checkpoint": str(student),
                         "initialized_from_teacher": init_from_teacher})
        # saved after every iteration, so a crash keeps what's done
        (out_dir / "recipe.json").write_text(json.dumps(
            {"first_teacher": args.teacher, "grid_size": grid_size, "teacher_mse_decay": args.teacher_mse_decay, "teacher_mse_floor": args.teacher_mse_floor,
             "teacher_mse_hold_cosine": args.teacher_mse_hold_cosine, "teacher_trust_tau": args.teacher_trust_tau, "batch_size": args.batch_size, "train_args": extra_args, "students": students}, indent=2))
        teacher = student

    print(f"\nrecipe done; final student: {teacher} (summary: {out_dir / 'recipe.json'})")


if __name__ == "__main__":
    main()
