"""Full training pipeline: runs every stage in order, each one feeding the next.

    1. global regressor G       train.py --history-len 0 (single-frame SnowCoverageRegressor)
    2. structural teacher       train.py --train-teacher (TEACHER_CONFIG: 4-layer ViT, 28x28)
    3. coarse-to-fine students  recipe_coarse_to_fine.py  (grid 7 -> ... -> 224)
    4. final student            recipe_final_student.py   (teacher: stage 3's last student)

G is passed to stages 3 and 4 with train.py's --global-encoder-checkpoint.

Any stage can be skipped by giving its checkpoint instead (on the command line
or as the argument's default below): --global-regressor, --teacher-structural,
--c2f-student. Pass 'train' to train a stage even when its argument has a
default. With --c2f-student given, stages 2 and 3 are skipped, and G defaults
to the one that student was trained with.

Any argument not listed below is passed on to every train.py run (e.g.
--epochs 20 --num-workers 2). Stage-specific arguments go in quoted strings:
--global-args, --teacher-args, --c2f-args, --final-args, e.g.
    --final-args "--teacher-mse-floor 0.1 --teacher-trust-tau 1"

Writes to <output-dir>/pipeline_<timestamp>/, with a pipeline.json summary
updated after every stage.

Example:
    python recipe_pipeline.py --teacher-structural checkpoints/20261112_184934/best --epochs 30
"""

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "train.py"
C2F_SCRIPT = ROOT / "recipe_coarse_to_fine.py"
FINAL_SCRIPT = ROOT / "recipe_final_student.py"


def checkpoint_arg(value):
    """'train' (any case) or '' -> None (train the stage), else the path."""
    return None if value is None or value.strip().lower() in ("", "train") else value


def run(command):
    print(f"\n{' '.join(map(str, command))}", flush=True)
    subprocess.run([str(part) for part in command], check=True)


def latest_best(run_dir):
    """train.py saves to <output-dir>/<timestamp>/best."""
    runs = sorted(path for path in Path(run_dir).glob("*/best") if path.is_dir())
    if not runs:
        raise RuntimeError(f"train.py saved no best checkpoint under {run_dir}")
    return runs[-1]


def latest_recipe(out_dir, prefix):
    """The recipe.json of the newest <out_dir>/<prefix>_<timestamp>/ run."""
    runs = sorted(Path(out_dir).glob(f"{prefix}_*/recipe.json"))
    if not runs:
        raise RuntimeError(f"no {prefix}_*/recipe.json under {out_dir}")
    return json.loads(runs[-1].read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--global-regressor",
                        default=None,
                        #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20261026_182201_vit_backbone/best",
                        help="Stage 1: existing global regressor checkpoint dir (default: train one)")
    parser.add_argument("--teacher-structural",
                        default=None,
                        #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/20261112_184934/best",
                        help="Stage 2: existing structural teacher checkpoint dir (default: train one)")
    parser.add_argument("--c2f-student",
                        default=None,
                        #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/recipe_20261130_185747/grid_224/20261130_202516/best",
                        help="Stage 3: existing last coarse-to-fine student (224x224) checkpoint dir, the final student's teacher (default: run recipe_coarse_to_fine.py)")
    parser.add_argument("--global-args", default="", help="Extra train.py arguments for stage 1, as one quoted string")
    parser.add_argument("--teacher-args", default="", help="Extra train.py arguments for stage 2, as one quoted string")
    parser.add_argument("--c2f-args", default="", help="Extra recipe_coarse_to_fine.py arguments for stage 3, as one quoted string")
    parser.add_argument("--final-args", default="", help="Extra recipe_final_student.py arguments for stage 4, as one quoted string")
<<<<<<< HEAD
    parser.add_argument("--epochs", type=int, default=30,
=======
    parser.add_argument("--epochs", type=int, default=1,
>>>>>>> main
                        help="If set, every train.py run of every stage uses this many epochs (overrides any --epochs in the other arguments)")
    parser.add_argument("--output-dir", default="checkpoints", help="Writes to <output-dir>/pipeline_<timestamp>/")
    args, common = parser.parse_known_args()
    # last on every command line, so it wins (argparse keeps the last value)
    epochs = ["--epochs", str(args.epochs)] if args.epochs is not None else []

    global_regressor = checkpoint_arg(args.global_regressor)
    teacher_structural = checkpoint_arg(args.teacher_structural)
    c2f_student = checkpoint_arg(args.c2f_student)
    if c2f_student is not None and global_regressor is None:
        # the G that student was trained with (saved in its checkpoint)
        checkpoint = torch.load(Path(c2f_student) / "model.pt", map_location="cpu", weights_only=True)
        global_regressor = checkpoint.get("global_encoder_checkpoint")
        print(f"--c2f-student given: using the global regressor it was trained with, {global_regressor}")

    out_dir = Path(args.output_dir) / datetime.now().strftime("pipeline_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"common_args": common, "epochs": args.epochs, "stages": {}}

    def record(stage, checkpoint, trained):
        summary["stages"][stage] = {"checkpoint": str(checkpoint), "trained": trained}
        # saved after every stage, so a crash keeps what's done
        (out_dir / "pipeline.json").write_text(json.dumps(summary, indent=2))

    # 1. global regressor
    if global_regressor is None:
        print("\n=== stage 1: global regressor ===", flush=True)
        stage_dir = out_dir / "global_regressor"
        # G is a SnowCoverageRegressor: drop a --use-heatmap-regressor meant for the later stages
        g_common = [arg for arg in common if arg != "--use-heatmap-regressor"]
        run([sys.executable, TRAIN_SCRIPT, "--history-len", "0", "--output-dir", stage_dir,
             *g_common, *shlex.split(args.global_args), *epochs])
        global_regressor = latest_best(stage_dir)
        record("global_regressor", global_regressor, True)
    else:
        record("global_regressor", global_regressor, False)
    global_args = ["--global-encoder-checkpoint", global_regressor]

    if c2f_student is None:
        # 2. structural teacher
        if teacher_structural is None:
            print("\n=== stage 2: structural teacher ===", flush=True)
            stage_dir = out_dir / "teacher_structural"
            run([sys.executable, TRAIN_SCRIPT, "--train-teacher", "--output-dir", stage_dir,
                 *common, *shlex.split(args.teacher_args), *epochs])
            teacher_structural = latest_best(stage_dir)
            record("teacher_structural", teacher_structural, True)
        else:
            record("teacher_structural", teacher_structural, False)

        # 3. coarse-to-fine students
        print("\n=== stage 3: coarse-to-fine self-distillation ===", flush=True)
        run([sys.executable, C2F_SCRIPT, "--teacher-structural", teacher_structural, "--output-dir", out_dir,
             *common, *global_args, *shlex.split(args.c2f_args), *epochs])
        c2f_student = latest_recipe(out_dir, "recipe")["stages"][-1]["checkpoint"]
        record("c2f_student", c2f_student, True)
    else:
        record("c2f_student", c2f_student, False)

    # 4. final student
    print("\n=== stage 4: final student ===", flush=True)
    run([sys.executable, FINAL_SCRIPT, "--teacher", c2f_student, "--output-dir", out_dir,
         *common, *global_args, *shlex.split(args.final_args), *epochs])
    final_student = latest_recipe(out_dir, "final_student")["students"][-1]["checkpoint"]
    record("final_student", final_student, True)

    print(f"\npipeline done; final student: {final_student} (summary: {out_dir / 'pipeline.json'})")


if __name__ == "__main__":
    main()
