#!/usr/bin/env python3
"""
train_distill.py  —  Top-level entry point for knowledge distillation.

Two-phase workflow
──────────────────
Phase 1 (--phase teacher):
    Train the teacher model normally. The teacher uses a large backbone
    (EfficientNetB0 or ResNet50) with optional ImageNet pre-training.
    The trained weights are saved to the checkpoint directory and reused
    in Phase 2.

    BETTER to train the teacher the normal way using train.py. It has augmentation and learning rate scheduler.

Phase 2 (--phase student):
    Load the pre-trained teacher (auto-detected from checkpoint dir) and
    train a lightweight student via knowledge distillation. The student
    is exported as a quantized TFLite model for edge deployment.

# Distill from your high-performance teacher
#python train_distill.py --phase student --teacher v30 --student v30_medium --classes 100 --color rgb --load-teacher "exported_models/100cls_RGB/digit_recognizer_v30_teacher_100cls_TIMESTAMP/model/best_model.keras" --epochs 80

Full pipeline (--phase all):
    Runs Phase 1 then Phase 2 sequentially.

Retrain existing models (--retrain-existing):
    Retrain existing edge models (v4, v16, etc.) using teacher guidance.
    Preserves model architecture while improving accuracy.

Examples
────────
# Train EfficientNet teacher — 10 classes, grayscale
python train_distill.py --phase teacher --teacher v30 --classes 10 --color gray

# Train EfficientNet teacher — 100 classes, RGB
python train_distill.py --phase teacher --teacher v30 --classes 100 --color rgb \\
    --teacher-epochs 100 --lr 0.001 --pretrained

# Distill a medium student from an existing teacher checkpoint
python train_distill.py --phase student --teacher v30 --student v30_medium \\
    --classes 100 --color rgb \\
    --load-teacher checkpoints/teacher_v30_100cls_rgb.keras \\
    --temperature 4 --alpha 0.7 --mode soft --epochs 80

# Full pipeline in one shot (train teacher then distill)
python train_distill.py --phase all --teacher v30 --student v30_medium \\
    --classes 10 --color gray --teacher-epochs 60 --epochs 60

# Retrain existing model with teacher
python train_distill.py --retrain-existing --existing-model v4 --teacher v30 \\
    --classes 10 --color gray --epochs 30

# Retrain v16 from checkpoint
python train_distill.py --retrain-existing --existing-model v16 \\
    --load-model-checkpoint checkpoints/v16_best.keras --teacher v30 --progressive

Available students
──────────────────
v30_micro, v30_small, v30_medium, v30_large  (depthwise separable)
v31_micro, v31_small, v31_medium, v31_large  (inverted residual + SE)
v32_small, v32_medium, v32_large, v32_xl     (V32 super-teachers trained via ensemble)

Available existing models for retraining
────────────────────────────────────────
v3, v4, v6, v7, v15, v16, v17, v18, v19
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path before other imports
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Set class/channel env-vars BEFORE importing parameters.py
if "DIGIT_NB_CLASSES" not in os.environ:
    os.environ["DIGIT_NB_CLASSES"] = "10"
if "DIGIT_INPUT_CHANNELS" not in os.environ:
    os.environ["DIGIT_INPUT_CHANNELS"] = "1"

import config as params
import config.distillation as dist_cfg
from config.validation import validate_full_config
from utils.train_distill_helper import (
    STUDENTS, TEACHERS, load_distillation_data, run_distillation_pipeline,
    train_teacher
)

# Optional project imports
try:
    from utils.retrain_with_teacher import main as retrain_main
except ImportError:
    retrain_main = None

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Knowledge distillation for digit recognizer",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # ── Phase ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["teacher", "student", "all"],
        help=(
            "Pipeline phase:\n"
            "  teacher – train teacher only\n"
            "  student – distill student from saved teacher\n"
            "  all     – teacher then student (default)"
        ),
    )

    # ── Model selection ────────────────────────────────────────────────────
    parser.add_argument(
        "--teacher", "--teachers",
        dest="teachers",
        type=str,
        nargs="+",
        default=None,
        help="Teacher backbone(s). Without this, --load-teachers or --teacher-weights,\n"
             "teachers are auto-discovered (fallback: v30)"
    )
    parser.add_argument(
        "--teacher-color",
        type=str,
        default=None,
        choices=["gray", "rgb"],
        help="Teacher color mode (defaults to student color)"
    )
    parser.add_argument(
        "--student",
        type=str,
        default="v30_medium",
        choices=list(STUDENTS.keys()) + params.get_available_model_names(),
        help="Student variant (default: v30_medium)"
    )

    # ── Dataset ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--classes",
        type=int,
        default=10,
        choices=[10, 100],
        help="Number of output classes (default: 10)"
    )
    parser.add_argument(
        "--color",
        type=str,
        default="gray",
        choices=["gray", "rgb"],
        help="Input color mode (default: gray)"
    )

    # ── Teacher training ───────────────────────────────────────────────────
    parser.add_argument(
        "--teacher-epochs",
        type=int,
        default=60,
        metavar="N",
        help="Teacher training epochs (default: 60)"
    )
    parser.add_argument(
        "--teacher-lr",
        type=float,
        default=1e-3,
        metavar="LR",
        help="Teacher learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        default=True,
        help="Use ImageNet pretrained backbone for teacher (default: True)"
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train teacher backbone from scratch (disables --pretrained)"
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze teacher backbone during training"
    )
    parser.add_argument(
        "--load-teachers",
        type=str,
        nargs="+",
        default=None,
        metavar="PATH",
        help="Paths to existing teacher .keras files (skip teacher training)"
    )
    
    parser.add_argument(
        "--teacher-weights",
        type=float,
        nargs="+",
        default=None,
        help="Weights for each teacher in the ensemble"
    )
    parser.add_argument(
        "--auto-teachers",
        action="store_true",
        default=None,
        help="Auto-discover all available teachers from exported_models/ + weight proportionally by Float32_Accuracy"
    )
    parser.add_argument(
        "--no-auto-teachers",
        action="store_true",
        help="Disable auto-teacher discovery"
    )

    # ── Distillation ───────────────────────────────────────────────────────
    parser.add_argument(
        "--epochs",
        type=int,
        default=dist_cfg.DISTILLATION_EPOCHS,
        metavar="N",
        help=f"Student distillation epochs (default: {dist_cfg.DISTILLATION_EPOCHS})"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=dist_cfg.DISTILLATION_LEARNING_RATE,
        metavar="LR",
        help=f"Student learning rate (default: {dist_cfg.DISTILLATION_LEARNING_RATE})"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=params.DISTILLATION_TEMPERATURE,
        help=f"Distillation temperature (default: {params.DISTILLATION_TEMPERATURE})"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=params.DISTILLATION_ALPHA,
        help=(
            f"Hard-label weight 0→1 (0=all teacher, 1=all hard) "
            f"(default: {params.DISTILLATION_ALPHA})"
        )
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=params.DISTILLATION_MODE,
        choices=["soft", "hard", "hybrid"],
        help=f"Distillation mode (default: {params.DISTILLATION_MODE})"
    )
    parser.add_argument(
        "--progressive",
        action="store_true",
        default=params.USE_PROGRESSIVE_DISTILLATION,
        help="Use ProgressiveDistiller (dynamic temperature & alpha)"
    )

    # ── exclude self-distillation ──────────────────────────────────────────
    parser.add_argument(
        "--exclude-self",
        action="store_true",
        default=False,
        help="Exclude the student's own frozen checkpoint from the teacher ensemble "
             "(self-distillation is enabled by default)"
    )

    # ── shared / infrastructure ────────────────────────────────────────────
    parser.add_argument(
        "--batch",
        type=int,
        default=dist_cfg.DISTILLATION_BATCH_SIZE,
        metavar="B",
        help=f"Batch size for both teacher and student training (default: {dist_cfg.DISTILLATION_BATCH_SIZE})"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        metavar="DIR",
        help="Directory for saving checkpoints (default: checkpoints/)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Directory for TFLite export (auto-generated if not set)"
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip TFLite quantization export"
    )
    parser.add_argument(
        "--tqt",
        action="store_true",
        default=True,
        help="Enable TQT/ESP-DL quantization pipeline for the student (default: enabled)"
    )
    parser.add_argument(
        "--no-tqt",
        action="store_false",
        dest="tqt",
        help="Disable TQT/ESP-DL quantization pipeline for the student"
    )
    parser.add_argument(
        "--target-hardware",
        type=str,
        default="esp32",
        choices=["esp32", "esp32s3", "esp32c3", "esp32p4"],
        help="Target ESP32 SoC for quantization parameters"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=params.TQT_COLLECTING_DEVICE,
        choices=["cpu", "cuda"],
        help=f"Device for TQT calibration/training (default: {params.TQT_COLLECTING_DEVICE})"
    )

    # ── Retrain existing model ────────────────────────────────────────────
    parser.add_argument(
        "--retrain-existing",
        action="store_true",
        help="Retrain an existing edge model (v4, v16) with teacher"
    )

    parser.add_argument(
        "--existing-model",
        type=str,
        default=None,
        choices=params.get_available_model_names(),
        help="Existing edge model to retrain (requires --retrain-existing)"
    )
    
    parser.add_argument(
        "--load-model-checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to existing model weights for retraining"
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Remember whether the user chose teachers before filling in the default
    explicit_teachers = any(
        v is not None for v in (args.teachers, args.load_teachers, args.teacher_weights)
    )
    if args.teachers is None:
        args.teachers = ["v30"]
    
    # ── Param sync ──────────────────────────────────────────────────────────
    # Ensure parameters.py reflects CLI args before any models are created
    params.NB_CLASSES = args.classes
    params.INPUT_CHANNELS = 1 if args.color == "gray" else 3
    params.update_derived_parameters()

    # Validate retraining doesn't conflict with phase
    if args.retrain_existing and args.existing_model:
        if args.phase != "all":
            logger.info("--retrain-existing overrides --phase. Running retraining pipeline.")
        
        if retrain_main is None:
            logger.error("Could not import retrain_with_teacher. Ensure utility is available.")
            sys.exit(1)
        
        # Redirect arguments to retrain_with_teacher
        redirect_args = [
            sys.argv[0],
            "--model", args.existing_model,
            "--teachers"
        ]
        redirect_args.extend(args.teachers)
        
        redirect_args.extend([
            "--classes", str(args.classes),
            "--color", args.color,
            "--temperature", str(args.temperature),
            "--alpha", str(args.alpha),
            "--mode", args.mode,
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--batch-size", str(args.batch),
        ])
        
        if args.progressive:
            redirect_args.append("--progressive")
        if args.load_model_checkpoint:
            redirect_args.extend(["--load-checkpoint", args.load_model_checkpoint])
        if args.load_teachers:
            redirect_args.append("--teacher-checkpoints")
            redirect_args.extend(args.load_teachers)
        if args.teacher_weights:
            redirect_args.append("--teacher-weights")
            redirect_args.extend([str(w) for w in args.teacher_weights])
        if args.teacher_color:
            redirect_args.extend(["--teacher-color", args.teacher_color])
        if not args.no_quantize:
            redirect_args.append("--quantize")
        if args.output_dir:
            redirect_args.extend(["--output-dir", args.output_dir])
        
        sys.argv = redirect_args
        retrain_main()
        return

    pretrained    = args.pretrained and not args.no_pretrained
    color_mode    = args.color
    num_classes   = args.classes
    export_quant  = not args.no_quantize

    # Quantization overrides
    # ── Auto-teachers resolution ───────────────────────────────────────────
    # --auto-teachers/--no-auto-teachers override; default is True only when no
    # teachers, checkpoints or weights were given.
    if args.no_auto_teachers:
        auto_teachers = False
    elif args.auto_teachers is not None:
        auto_teachers = True
    else:
        auto_teachers = not explicit_teachers

    if args.tqt:
        params.USE_TQT_PIPELINE = True
    
    if args.device:
        params.TQT_COLLECTING_DEVICE = args.device
    if not args.tqt:
        params.USE_TQT_PIPELINE = False

    logger.info("=" * 60)
    logger.info("🚀  Distillation Configuration")
    logger.info("=" * 60)
    logger.info(f"  Phase:           {args.phase}")
    logger.info(f"  Teachers:        {args.teachers}")
    logger.info(f"  Student:         {args.student}")
    logger.info(f"  Classes:         {num_classes}")
    logger.info(f"  Color mode:      {color_mode.upper()}")
    logger.info(f"  Pretrained:      {pretrained}")
    logger.info(f"  Temperature:     {args.temperature}")
    logger.info(f"  Alpha:           {args.alpha}")
    logger.info(f"  Mode:            {args.mode}")
    logger.info(f"  Progressive:     {args.progressive}")
    logger.info(f"  TQT Pipeline:    {params.USE_TQT_PIPELINE}")
    logger.info("=" * 60)

    if args.phase == "teacher":
        # ── Train teacher only ────────────────────────────────────────────
        x_train, y_train, x_val, y_val, x_test, y_test = load_distillation_data(
            num_classes=num_classes,
            color_mode=color_mode,
        )
        
        for t_type in args.teachers:
            # ── Output directory logic (similar to train.py) ───────────────────
            color_label = color_mode.upper()
            timestamp = datetime.now().strftime("%m%d_%H%M")
            
            # Determine logits vs softmax suffix
            activation_suffix = "LOGITS" if getattr(params, 'USE_LOGITS', False) else "SOFTMAX"
            
            # Pattern: teacher_[model]_[classes]_[color]_FLOAT_[activation]_[timestamp]
            run_folder = f"teacher_{t_type}_{num_classes}cls_{color_label}_FLOAT_{activation_suffix}_{timestamp}"
            
            # Use category-based nesting consistent with project standard
            output_dir = os.path.join("exported_models", f"{num_classes}cls_{color_label}", run_folder)
            # Main model assets go into 'model' subdirectory
            model_dir = os.path.join(output_dir, "model")
            os.makedirs(model_dir, exist_ok=True)

            train_teacher(
                teacher_type=t_type,
                num_classes=num_classes,
                color_mode=color_mode,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                epochs=args.teacher_epochs,
                batch_size=args.batch,
                learning_rate=args.teacher_lr,
                checkpoint_dir=model_dir, # Save in model/ folder
                pretrained=pretrained,
                freeze_backbone=args.freeze_backbone,
            )
            logger.info(f"Teacher training session saved to: {output_dir}")

    elif args.phase == "student":
        # ── Distill student from existing teacher ─────────────────────────
        run_distillation_pipeline(
            teacher_types=args.teachers,
            teacher_checkpoints=args.load_teachers,
            teacher_weights=args.teacher_weights,
            teacher_color=args.teacher_color if args.teacher_color else args.color,
            student_variant=args.student,
            num_classes=num_classes,
            color_mode=color_mode,
            # Skip teacher training
            teacher_epochs=0,
            teacher_lr=args.teacher_lr,
            teacher_pretrained=pretrained,
            teacher_freeze_backbone=args.freeze_backbone,
            # Student
            student_epochs=args.epochs,
            student_lr=args.lr,
            temperature=args.temperature,
            alpha=args.alpha,
            mode=args.mode,
            use_progressive=args.progressive,
            batch_size=args.batch,
            checkpoint_dir=args.checkpoint_dir,
            output_dir=args.output_dir,
            export_quantized=export_quant,
            use_tqt=params.USE_TQT_PIPELINE,
            target_hardware=args.target_hardware,
            exclude_self=args.exclude_self,
            auto_teachers=auto_teachers,
        )

    else:  # "all"
        # ── Full pipeline ─────────────────────────────────────────────────
        results = run_distillation_pipeline(
            teacher_types=args.teachers,
            teacher_color=args.teacher_color,
            student_variant=args.student,
            num_classes=num_classes,
            color_mode=color_mode,
            teacher_checkpoints=args.load_teachers,
            teacher_weights=args.teacher_weights,
            teacher_epochs=args.teacher_epochs,
            teacher_lr=args.teacher_lr,
            teacher_pretrained=pretrained,
            teacher_freeze_backbone=args.freeze_backbone,
            student_epochs=args.epochs,
            student_lr=args.lr,
            temperature=args.temperature,
            alpha=args.alpha,
            mode=args.mode,
            use_progressive=args.progressive,
            batch_size=args.batch,
            checkpoint_dir=args.checkpoint_dir,
            output_dir=args.output_dir,
            export_quantized=export_quant,
            use_tqt=params.USE_TQT_PIPELINE,
            target_hardware=args.target_hardware,
            exclude_self=args.exclude_self,
            auto_teachers=auto_teachers,
        )

        logger.info("\n" + "=" * 60)
        logger.info("✅  DISTILLATION COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Teacher accuracy:  {results['teacher']['accuracy']:.4f}")
        logger.info(f"  Student accuracy:  {results['student']['accuracy']:.4f}")
        logger.info(
            f"  Accuracy retention: "
            f"{results['comparison']['accuracy_retention']:.2%}"
        )
        logger.info(
            f"  Compression ratio:  "
            f"{results['comparison']['compression_ratio']:.1f}×"
        )
        if results["student"].get("tflite_path"):
            logger.info(f"  TFLite export:     {results['student']['tflite_path']}")


if __name__ == "__main__":
    validate_full_config()
    main()
