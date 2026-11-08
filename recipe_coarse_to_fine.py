"""Coarse-to-fine HeatmapRegressor training recipe.

Trains a chain of HeatmapRegressors on ever finer grids, each one the
coarse teacher of the next:

    grid S  ->  grid 2S  ->  grid 4S  ->  ...  ->  grid --final-grid (56)

Every stage is a train.py run with --use-heatmap-regressor --grid-size <g>
(the backbone is HeatmapRegressor's default; Swin only supports grid 56),
--teacher-coarse = the previous stage's best checkpoint (its cell consistency
loss, HeatmapRegressor's teacher_coarse_weight), and the same
--teacher-structural throughout. The first stage (grid S) has no coarse
teacher: it is trained with the structural teacher only, unless
--coarse-teacher gives an existing grid-S checkpoint to start from (then the
first trained stage is 2S). --teacher-structural and --coarse-teacher default
to train.py's --teacher-structural and --teacher-coarse defaults; pass
--coarse-teacher none to train the grid-S stage instead. The last doubling is capped at --final-grid
(e.g. 32 -> 56). Every grid must divide 224.

Any argument not listed below is passed on to every train.py run
(e.g. --epochs 20 --augment --batch-size 8). --batch-sizes overrides the
batch size per grid, e.g. --batch-sizes 4:16,8:8,56:2 (other grids keep
--batch-size, or train.py's default).

Example:
    python training_recipe.py --start-grid 4 \\
        --teacher-structural checkpoints/DV_20261027_201109_teacher/best --epochs 20 --augment
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from train import build_parser as build_train_parser
from utils.teacher_heatmaps import teacher_grid_shape

IMAGE_SIZE = 224
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"


def grid_schedule(start_grid, final_grid):
    """[start, 2*start, 4*start, ..., final]: doubling, the last step capped at final_grid."""
    grids = [start_grid]
    while grids[-1] < final_grid:
        grids.append(min(grids[-1] * 2, final_grid))
    for grid in grids:
        if IMAGE_SIZE % grid:
            raise ValueError(f"grid {grid} doesn't divide {IMAGE_SIZE} (schedule {grids}); pick another --start-grid")
    return grids


def parse_batch_sizes(text):
    """'4:16,8:8' -> {4: 16, 8: 8}."""
    try:
        return {int(grid): int(size) for grid, size in (item.split(":") for item in text.split(",") if item.strip())}
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected grid:batch_size pairs like 4:16,8:8, got {text!r}")


def train_stage(grid, teacher_structural, teacher_coarse, stage_dir, extra_args, batch_size=None):
    """One train.py run at `grid`; returns its best checkpoint dir. `batch_size`
    overrides any --batch-size in `extra_args` (argparse keeps the last one)."""
    command = [sys.executable, str(TRAIN_SCRIPT), "--use-heatmap-regressor", "--grid-size", str(grid),
               "--teacher-structural", str(teacher_structural), "--output-dir", str(stage_dir), *extra_args]
    # empty when None, so train.py's own --teacher-coarse default isn't used instead
    command += ["--teacher-coarse", str(teacher_coarse) if teacher_coarse is not None else ""]
    if batch_size is not None:
        command += ["--batch-size", str(batch_size)]
    print(f"\n=== grid {grid}x{grid}: coarse teacher {teacher_coarse} ===\n{' '.join(command)}", flush=True)
    subprocess.run(command, check=True)
    # train.py saves to <output-dir>/<timestamp>/best
    runs = sorted(path for path in stage_dir.glob("*/best") if path.is_dir())
    if not runs:
        raise RuntimeError(f"grid {grid}: train.py saved no best checkpoint under {stage_dir}")
    return runs[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-grid", type=int, default=7, help="Coarsest grid size, e.g. 4")
    parser.add_argument("--final-grid", type=int, default=224, help="Finest grid size, the last student's")
    train_defaults = build_train_parser().parse_args([])
    parser.add_argument("--teacher-structural", default=train_defaults.teacher_structural,
                        help="Structural teacher checkpoint dir, used by every stage (default: train.py's --teacher-structural default)")
    parser.add_argument("--coarse-teacher", default=train_defaults.teacher_coarse,
                        help="Existing checkpoint dir trained on --start-grid, used as the first coarse teacher instead of training one "
                             "(default: train.py's --teacher-coarse default; 'none' to train the --start-grid stage)")
    parser.add_argument("--batch-sizes", type=parse_batch_sizes, default={7:16,14:16,28:16,56:16,112:8,224:2}, # {4:8,8:4,16:4,32:4,56:1}
                        help="Per-grid batch sizes as grid:batch_size pairs, e.g. 4:16,8:8,56:2 (other grids: --batch-size or train.py's default)")
    parser.add_argument("--output-dir", default="checkpoints", help="The recipe writes to <output-dir>/recipe_<timestamp>/grid_<g>/")
    args, extra_args = parser.parse_known_args()
    if args.teacher_structural is None:
        parser.error("--teacher-structural is required (train.py has no default for it)")
    if args.coarse_teacher is not None and args.coarse_teacher.lower() == "none":
        args.coarse_teacher = None
    if args.coarse_teacher is not None:
        # known once train.py has precomputed its heatmaps (utils/teacher_heatmaps.py)
        coarse_grid = teacher_grid_shape(args.coarse_teacher)
        if coarse_grid is not None and coarse_grid != (args.start_grid, args.start_grid):
            parser.error(f"--coarse-teacher {args.coarse_teacher} is on a {coarse_grid[0]}x{coarse_grid[1]} grid, not "
                         f"--start-grid {args.start_grid}: pass --start-grid {coarse_grid[0]}, or --coarse-teacher none")

    grids = grid_schedule(args.start_grid, args.final_grid)
    recipe_dir = Path(args.output_dir) / datetime.now().strftime("recipe_%Y%m%d_%H%M%S")
    recipe_dir.mkdir(parents=True, exist_ok=True)
    print(f"grid schedule: {' -> '.join(map(str, grids))}, writing to {recipe_dir}")
    unused = sorted(set(args.batch_sizes) - set(grids))
    if unused:
        print(f"warning: --batch-sizes has grids not in the schedule: {unused}")

    stages = []
    teacher_coarse = args.coarse_teacher
    if teacher_coarse is not None:
        stages.append({"grid": grids[0], "checkpoint": str(teacher_coarse), "teacher_coarse": None, "trained": False})
        grids = grids[1:]
    for grid in grids:
        batch_size = args.batch_sizes.get(grid)
        best = train_stage(grid, args.teacher_structural, teacher_coarse, recipe_dir / f"grid_{grid}", extra_args, batch_size)
        stages.append({"grid": grid, "checkpoint": str(best), "teacher_coarse": teacher_coarse, "trained": True,
                       "batch_size": batch_size})
        # saved after every stage, so a crash keeps what's done
        (recipe_dir / "recipe.json").write_text(json.dumps(
            {"teacher_structural": args.teacher_structural, "train_args": extra_args, "stages": stages}, indent=2))
        teacher_coarse = str(best)

    print(f"\nrecipe done; final student: {teacher_coarse} (summary: {recipe_dir / 'recipe.json'})")


if __name__ == "__main__":
    main()
