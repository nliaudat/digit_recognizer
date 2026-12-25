#!/usr/bin/env python3
"""
utils/train_distillation.py
─────────────────────────────────────────────────────────────────────────────
Knowledge-distillation training helpers integrated with the project data
pipeline.  Called from the top-level ``train_distill.py`` entry-point.

Workflow
────────
1. Load data via the project's existing ``get_data_splits`` / preprocess stack.
2. Optionally train (or load) the teacher using the normal Keras compile/fit
   flow — same loss / callbacks used in ``train.py``.
3. Build the student (v30 or v31, any size variant, gray or RGB).
4. Wrap both in ``Distiller`` and train the student via knowledge distillation.
5. Export the trained student with TFLite quantization.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

# ── Project root setup ──────────────────────────────────────────────────
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config as params
import config.distillation as dist_cfg
from models.model_factory import create_model_by_name
from utils import (
    get_data_splits, preprocess_for_inference, preprocess_for_training
)
from utils.augmentation import (
    setup_augmentation_for_training, print_augmentation_summary
)
from utils.distiller import (
    DistillationProgressCallback, Distiller, MixedInputDistiller,
    ProgressiveDistiller, AdaptiveEnsembleDistiller
)
from utils.ensemble_teacher import EnsembleTeacher, AdaptiveEnsembleTeacher
from utils.export_onnx import export_keras_to_onnx
from utils.losses import (
    DynamicFocalLoss, DynamicSparseFocalLoss, focal_loss, sparse_focal_loss
)
from utils.model_distiller_utils import (
    compare_teacher_student, evaluate_distilled_model, export_student_for_edge,
    freeze_teacher_model, get_model_size_kb, load_teacher_from_checkpoint,
    save_distillation_results
)
from utils.train_analyse import (
    analyze_confusion_matrix, analyze_training_history, verify_tflite_full_qat
)
from utils.train_helpers import save_model_summary_to_file
from utils.train_progressbar import TQDMProgressBar
from utils.train_qat_helper import create_qat_model
from utils.train_trainingmonitor import TrainingMonitor
from quantize_espdl import validate_model_for_tqt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry maps
# ---------------------------------------------------------------------------

TEACHERS: Dict[str, Any] = {}

STUDENTS: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Data loading — delegates to the project's existing pipeline
# ---------------------------------------------------------------------------

def load_distillation_data(
    num_classes: int,
    color_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and preprocess the dataset using the project's multi-source loader.

    Temporarily overrides the global ``params.NB_CLASSES`` and
    ``params.INPUT_CHANNELS`` so the project pipeline loads the correct
    label files and resizes to the right channel count.

    Returns:
        (x_train, y_train, x_val, y_val, x_test, y_test)
    """
    # ── Save current globals and apply overrides ──────────────────────────
    _prev_classes  = params.NB_CLASSES
    _prev_channels = params.INPUT_CHANNELS

    params.NB_CLASSES   = num_classes
    params.INPUT_CHANNELS = 1 if color_mode == "gray" else 3
    params.update_derived_parameters()

    try:
        logger.info(
            f"Loading dataset: {num_classes} classes, "
            f"color_mode={color_mode} → INPUT_CHANNELS={params.INPUT_CHANNELS}"
        )
        (x_train_raw, y_train_raw), (x_val_raw, y_val_raw), (x_test_raw, y_test_raw) = get_data_splits()

        x_train = preprocess_for_training(x_train_raw)
        x_val   = preprocess_for_training(x_val_raw)
        x_test  = preprocess_for_training(x_test_raw)  # USE TRAINING PREPROCESS FOR EVAL OF KERAS MODEL

        logger.info(
            f"Dataset loaded — train: {len(x_train)}, "
            f"val: {len(x_val)}, test: {len(x_test)}"
        )
        logger.info(f"Input shape: {x_train.shape[1:]}")

        return x_train, y_train_raw, x_val, y_val_raw, x_test, y_test_raw

    finally:
        # ── Always restore globals ────────────────────────────────────────
        params.NB_CLASSES   = _prev_classes
        params.INPUT_CHANNELS = _prev_channels
        params.update_derived_parameters()


# ---------------------------------------------------------------------------
# Teacher training
# ---------------------------------------------------------------------------

def train_teacher(
    teacher_type: str,
    num_classes: int,
    color_mode: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    checkpoint_dir: str = "checkpoints",
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> tf.keras.Model:
    """
    Train a teacher model from scratch (or with pretrained ImageNet backbone).

    The teacher uses the *same* input shape as the student (32×20, gray or RGB)
    so that both can be evaluated on the same validation data.

    Returns:
        Trained teacher model.
    """
    tf.keras.backend.clear_session()
    channels = 1 if color_mode == "gray" else 3
    input_shape = (params.INPUT_HEIGHT, params.INPUT_WIDTH, channels)

    logger.info("=" * 60)
    logger.info(f"Training Teacher: {teacher_type} | {num_classes} classes | {color_mode.upper()}")
    logger.info("=" * 60)

    if teacher_type in TEACHERS:
        builder = TEACHERS[teacher_type]
        teacher = builder(
            num_classes=num_classes,
            input_shape=input_shape,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        teacher = builder(
            num_classes=num_classes,
            input_shape=input_shape,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
    else:
        teacher = create_model_by_name(
            teacher_type,
            num_classes=num_classes,
            input_shape=input_shape,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
    teacher.summary(print_fn=logger.info)

    teacher.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        # Softmax if params.USE_LOGITS is False, otherwise logits
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=params.USE_LOGITS),
        metrics=["accuracy"],
    )

    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Standardize checkpoint path to follow project pattern: exported_models/xxx/model/
    ckpt_path = os.path.join(
        checkpoint_dir,
        f"best_model.keras"
    )
    
    # ── Parity with train.py: Logging and Monitoring ─────────────────────
    
    # Training logs and monitor
    log_csv_path = os.path.join(checkpoint_dir, "training_log.csv")
    monitor = TrainingMonitor(checkpoint_dir)

    class TrainingMonitorCallbackWrapper(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            monitor.model = self.model
            monitor.on_epoch_end(epoch, logs)

    callbacks = [
        tf.keras.callbacks.CSVLogger(log_csv_path),
        TrainingMonitorCallbackWrapper(),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", factor=0.5, patience=5, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    try:
        history = teacher.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=2,
        )
    except KeyboardInterrupt:
        logger.info("\n⚠️  Teacher training interrupted by user (KeyboardInterrupt)")
        logger.info("   Saving best weights and continuing...")
        history = teacher.history if (hasattr(teacher, 'history') and teacher.history is not None) else {}
    
    monitor.save_training_plots()
    
    # Save model summary
    save_model_summary_to_file(teacher, checkpoint_dir)
    
    # Generate Analysis folder
    try:
        analysis_dir = os.path.join(checkpoint_dir, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)
        # We use whole x_val for teacher since it's small usually
        analyze_confusion_matrix(teacher, x_val, y_val, save_path=analysis_dir)
        if os.path.exists(log_csv_path):
            analyze_training_history(log_csv_path, save_path=analysis_dir)
    except Exception as e:
        logger.warning(f"⚠️ Teacher analysis failed: {e}")

    if history is not None and hasattr(history, 'history'):
        val_accs = history.history.get("val_accuracy", [])
        best_val_acc = max(val_accs) if val_accs else 0.0
    elif history is not None and isinstance(history, dict):
        val_accs = history.get("val_accuracy", [])
        best_val_acc = max(val_accs) if val_accs else 0.0
    else:
        best_val_acc = 0.0
    logger.info(f"Teacher best val_accuracy: {best_val_acc:.4f}")
    logger.info(f"Teacher checkpoint saved → {ckpt_path}")
    return teacher


# ---------------------------------------------------------------------------
# Student distillation training
# ---------------------------------------------------------------------------

def train_student_distillation(
    teacher: tf.keras.Model,
    student_variant: str,
    num_classes: int,
    color_mode: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    temperature: float = 4.0,
    alpha: float = 0.7,
    mode: str = "soft",
    use_progressive: bool = False,
    checkpoint_dir: str = "checkpoints",
    student_checkpoint: Optional[str] = None,
    adaptive_teacher: Optional[AdaptiveEnsembleTeacher] = None,
) -> Tuple[Distiller, Dict]:
    """
    Train a student model via knowledge distillation from a frozen teacher.

    Args:
        teacher:            Pre-trained frozen teacher model.
        student_variant:    Key from STUDENTS dict, e.g. 'v30_medium'.
        num_classes:        10 or 100.
        color_mode:         'gray' or 'rgb'.
        x_train/y_train:    Training data (preprocessed).
        x_val/y_val:        Validation data (preprocessed).
        epochs:             Max training epochs.
        batch_size:         Batch size.
        learning_rate:      Initial LR for Adam.
        temperature:        KL softening temperature.
        alpha:              Hard-label weight (0 = all teacher, 1 = all hard).
        mode:               'soft' | 'hard' | 'hybrid'.
        use_progressive:    Use ProgressiveDistiller (dynamic T and alpha).
        checkpoint_dir:     Directory to save student checkpoints.
        student_checkpoint: Path to existing student weights, or None for auto-discover.

    Returns:
        (distiller, history_dict)
    """
    channels   = 1 if color_mode == "gray" else 3
    input_shape = (params.INPUT_HEIGHT, params.INPUT_WIDTH, channels)

    logger.info("=" * 60)
    logger.info(f"Distilling → Student: {student_variant}")
    logger.info(f"Mode: {mode} | T={temperature} | alpha={alpha} | progressive={use_progressive}")
    logger.info("=" * 60)

    # ── Build student ──────────────────────────────────────────────────────
    if student_variant in STUDENTS:
        builder = STUDENTS[student_variant]
        student = builder(num_classes=num_classes, input_shape=input_shape)
    else:
        student = create_model_by_name(student_variant, num_classes=num_classes, input_shape=input_shape)
    
    # Wrap student for QAT if enabled in parameters
    if getattr(params, 'USE_QAT', False) and getattr(params, 'QUANTIZE_MODEL', False):
        logger.info(f"🎯 Wrapping student {student_variant} for QAT...")
        student = create_qat_model(student)
    logger.info(f"Student parameters: {student.count_params():,}")
    logger.info(f"Estimated INT8 size: {get_model_size_kb(student):.1f} KB")

    # ── Auto-discover pre-trained student weights ─────────────────────────
    # If no explicit student_checkpoint was passed, search for an existing
    # direct-trained model in exported_models/ that matches this student
    # variant, class count, and color mode.
    actual_student_path = student_checkpoint
    if actual_student_path is None:
        try:
            from utils.retrain_with_teacher import find_best_checkpoint
            actual_student_path = find_best_checkpoint(student_variant, num_classes, color_mode)
        except Exception:
            actual_student_path = None

    if actual_student_path and os.path.exists(actual_student_path):
        logger.info(f"📦 Found pre-trained student weights: {actual_student_path}")
        try:
            # Use load_weights (architecture is already built above)
            student.load_weights(actual_student_path)
            logger.info("   ✅ Weights loaded — student starts from existing knowledge.")
            logger.info("   📊 Distillation will refine, not teach from scratch.")
        except Exception as e:
            logger.warning(f"   ⚠️ Could not load weights: {e}")
            logger.info("   Training student from random initialization instead.")
    else:
        logger.info("   No pre-trained student found — training from random weights.")

    # ── Build distiller ────────────────────────────────────────────────────
    
    # If AdaptiveEnsembleTeacher was passed, use AdaptiveEnsembleDistiller
    if adaptive_teacher is not None:
        logger.info("🎯 Using AdaptiveEnsembleDistiller for training...")
        distiller = AdaptiveEnsembleDistiller(
            student=student,
            adaptive_teacher=adaptive_teacher,
            mode=mode,
            alpha=alpha,
        )
        distiller.set_total_epochs(epochs)
        logger.info(f"   total_epochs={epochs} (for self-teacher weight ramp)")
    else:
        # Check for channel mismatch (e.g. Grayscale student, RGB teacher)
        teacher_channels = teacher.input_shape[-1]
        student_channels = student.input_shape[-1]
        
        teacher_input_fn = None
        if student_channels == 1 and teacher_channels == 3:
            logger.info("Detected mismatched channels: Grayscale student -> RGB teacher. Using MixedInputDistiller.")
            teacher_input_fn = lambda x: tf.image.grayscale_to_rgb(x)
        
        if use_progressive:
            # Derive final values from config (config/distillation.py).
            progressive_final_temp = max(
                dist_cfg.PROGRESSIVE_MIN_FINAL_TEMP,
                temperature * dist_cfg.PROGRESSIVE_FINAL_TEMP_RATIO
            )
            progressive_final_alpha = min(
                dist_cfg.PROGRESSIVE_MAX_FINAL_ALPHA,
                alpha + dist_cfg.PROGRESSIVE_FINAL_ALPHA_SHIFT
            )

            if teacher_input_fn:
                logger.warning("ProgressiveDistiller does not natively support MixedInputDistiller logic yet. Using standard MixedInputDistiller.")
                distiller = MixedInputDistiller(
                    student=student,
                    teacher=teacher,
                    teacher_input_fn=teacher_input_fn,
                    temperature=temperature,
                    alpha=alpha,
                    mode=mode,
                )
            else:
                logger.info(
                    f"ProgressiveDistiller: initial T={temperature} α={alpha} "
                    f"→ final T={progressive_final_temp} α={progressive_final_alpha}"
                )
                distiller = ProgressiveDistiller(
                    student=student,
                    teacher=teacher,
                    initial_temperature=temperature,
                    final_temperature=progressive_final_temp,
                    initial_alpha=alpha,
                    final_alpha=progressive_final_alpha,
                    total_epochs=epochs,
                    mode=mode,
                )
        else:
            if teacher_input_fn:
                distiller = MixedInputDistiller(
                    student=student,
                    teacher=teacher,
                    teacher_input_fn=teacher_input_fn,
                    temperature=temperature,
                    alpha=alpha,
                    mode=mode,
                )
            else:
                distiller = Distiller(
                    student=student,
                    teacher=teacher,
                    temperature=temperature,
                    alpha=alpha,
                    mode=mode,
                )

    # Use optimizer from config (config/models.py OPTIMIZER_TYPE)
    lr = learning_rate
    opt_type = params.OPTIMIZER_TYPE
    if opt_type == "nadam":
        optimizer = tf.keras.optimizers.Nadam(learning_rate=lr)
    elif opt_type == "adamw":
        optimizer = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=dist_cfg.SUPER_STUDENT_WEIGHT_DECAY)
    elif opt_type == "rmsprop":
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=lr)
    elif opt_type == "sgd":
        optimizer = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    # ── Student loss function ────────────────────────────────────────────
    student_loss_for_compile = None
    if dist_cfg.DISTILLATION_USE_FOCAL_LOSS:
        from utils.losses import DynamicSparseFocalLoss
        import config.losses as loss_cfg
        student_loss_for_compile = DynamicSparseFocalLoss(
            gamma=loss_cfg.FOCAL_GAMMA,
            alpha=loss_cfg.FOCAL_ALPHA,
            nb_classes=num_classes,
            from_logits=params.USE_LOGITS,
        )
        logger.info(
            f"🎯 Using DynamicSparseFocalLoss for student hard-label branch "
            f"(γ={loss_cfg.FOCAL_GAMMA}, α={loss_cfg.FOCAL_ALPHA})"
        )

    distiller.compile(
        optimizer=optimizer,
        metrics=["accuracy"],
        student_loss_fn=student_loss_for_compile,
    )
    
    # Build to initialize weights and avoid warnings
    distiller.build((None,) + input_shape)

    # ── Callbacks ──────────────────────────────────────────────────────────
    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(
        checkpoint_dir,
        f"best_model.keras"
    )
    callbacks = [
        DistillationProgressCallback(),  # Sync current_epoch for schedules
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            factor=getattr(params, 'LR_SCHEDULER_FACTOR', 0.5),
            patience=getattr(params, 'LR_SCHEDULER_PATIENCE', 5),
            min_lr=getattr(params, 'LR_SCHEDULER_MIN_LR', 1e-6),
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            min_delta=dist_cfg.DISTILLATION_MIN_DELTA,
            patience=dist_cfg.DISTILLATION_EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    # Add CSV text logger and Monitor for plots
    log_csv_path = os.path.join(checkpoint_dir, "training_log.csv")
    callbacks.append(tf.keras.callbacks.CSVLogger(log_csv_path))
    
    monitor = TrainingMonitor(checkpoint_dir)
    
    class TrainingMonitorCallbackWrapper(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            monitor.model = self.model
            monitor.on_epoch_end(epoch, logs)
            
    callbacks.append(TrainingMonitorCallbackWrapper())
    
    # Add tqdm progress bar (same as train.py)
    callbacks.append(TQDMProgressBar(total_epochs=epochs, monitor=monitor))

    # ── Augmentation: Build tf.data pipeline if enabled ───────────────────
    use_aug = dist_cfg.DISTILLATION_USE_DATA_AUGMENTATION

    def _do_fit():
        if use_aug:
            logger.info("🔄 Enabling inline data augmentation for student distillation...")
            train_dataset, val_dataset, _ = setup_augmentation_for_training(
                x_train, y_train, x_val, y_val, debug=False
            )
            return distiller.fit(
                train_dataset,
                epochs=epochs,
                validation_data=val_dataset,
                callbacks=callbacks,
                verbose=2,
            )
        else:
            return distiller.fit(
                x_train, y_train,
                validation_data=(x_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=2,
            )

    try:
        history = _do_fit()
    except KeyboardInterrupt:
        logger.info("\n⚠️  Training interrupted by user (KeyboardInterrupt)")
        logger.info("   Saving best weights and continuing with export...")
        # Keras fit() returns a partial History on interrupt with whatever
        # epochs completed. EarlyStopping(restore_best_weights=True) has already
        # restored the best weights on the distiller, and ModelCheckpoint has
        # saved the best model to ckpt_path.
        history = distiller.history if hasattr(distiller, 'history') else None

    monitor.save_training_plots()

    if history is not None and hasattr(history, 'history'):
        best_val_acc = max(history.history.get("val_accuracy", [0.0]))
    elif history is not None and isinstance(history, dict):
        best_val_acc = max(history.get("val_accuracy", [0.0]))
    else:
        best_val_acc = 0.0
    logger.info(f"Student best val_accuracy: {best_val_acc:.4f}")
    logger.info(f"Student checkpoint saved → {ckpt_path}")

    return distiller, (history.history if hasattr(history, 'history') else history or {})


# ---------------------------------------------------------------------------
# Auto-discover teachers from exported_models/ + model_comparison.csv
# ---------------------------------------------------------------------------

def _canonical_model_name(name: str) -> str:
    """``digit_recognizer_v16`` and ``v16`` are the same model."""
    return name[len("digit_recognizer_"):] if name.startswith("digit_recognizer_") else name


def _parse_model_name(dirname: str) -> str:
    """Extract model name from a directory like
    ``digit_recognizer_v37_teacher_10cls_RGB_TQT_SOFTMAX_0709_1625`` → ``v37_teacher``
    """
    name = _canonical_model_name(dirname)
    # Folders written by --phase teacher are named teacher_<model>_<N>cls_...
    if name.startswith("teacher_"):
        name = _canonical_model_name(name[len("teacher_"):])
    # The model name ends at the first _<N>cls_ pattern
    m = re.match(r"^(.+?)_\d+cls_", name)
    if m:
        return m.group(1)
    return name


def discover_teachers(
    num_classes: int,
    color_mode: str,
    exclude_model: str = "",
    student_model: str = "",
) -> Tuple[List[str], List[str], List[float]]:
    """Auto-discover teacher .keras checkpoints + proportional accuracy weights
    from ``exported_models/{n}cls_{color}/`` and its ``model_comparison.csv``.

    Returns:
        (teacher_names, checkpoint_paths, teacher_weights)
    """
    exclude_model = _canonical_model_name(exclude_model)
    student_model = _canonical_model_name(student_model) or exclude_model
    color_label = color_mode.upper()
    models_dir = os.path.join("exported_models", f"{num_classes}cls_{color_label}")
    csv_path = os.path.join(models_dir, "test_results", "model_comparison.csv")

    # ── 1. Find all directories with best_model.keras ──────────────────────
    candidates: Dict[str, str] = {}  # dirname → best_model.keras path
    if os.path.isdir(models_dir):
        for entry in os.listdir(models_dir):
            full = os.path.join(models_dir, entry)
            # train.py saves at the run root, --phase teacher saves under model/
            ckpt = os.path.join(full, "best_model.keras")
            if not os.path.isfile(ckpt):
                ckpt = os.path.join(full, "model", "best_model.keras")
            if os.path.isdir(full) and os.path.isfile(ckpt):
                # Exclude student model itself
                if exclude_model and _parse_model_name(entry) == exclude_model:
                    continue
                # Skip previous distillation outputs (students, never valid teachers)
                if entry.startswith("distilled_"):
                    continue
                candidates[entry] = ckpt

    if not candidates:
        logger.warning("No teacher candidates found in %s", models_dir)
        return [], [], []

    # ── 2. Read model_comparison.csv for Float32_Accuracy ──────────────────
    acc_map: Dict[str, float] = {}  # dirname → Float32_Accuracy
    if os.path.isfile(csv_path):
        import csv
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dname = row.get("Directory", "").strip()
                try:
                    acc = float(row.get("Float32_Accuracy", "0"))
                except ValueError:
                    acc = 0.0
                if dname:
                    # The CSV's Directory column is the folder name (no path prefix)
                    acc_map[dname] = max(acc_map.get(dname, 0.0), acc)

    # ── 3. Look up student's own baseline accuracy from the CSV ────────────
    student_acc: Optional[float] = None
    if student_model and os.path.isfile(csv_path):
        import csv
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dname = row.get("Directory", "").strip()
                try:
                    acc = float(row.get("Float32_Accuracy", "0"))
                except ValueError:
                    acc = 0.0
                if dname and _parse_model_name(dname) == student_model and acc > 0:
                    if student_acc is None or acc > student_acc:
                        student_acc = acc

    # ── 4. Optional accuracy filter (off when the margin is 0) ─────────────
    margin = getattr(dist_cfg, 'AUTO_TEACHER_MIN_ACCURACY_MARGIN', 0.001)
    min_threshold = (student_acc + margin) if student_acc is not None and margin > 0 else 0.0

    raw: List[Tuple[float, str, str]] = []  # (acc, dirname, ckpt_path)
    for dname, ckpt_path in candidates.items():
        acc = acc_map.get(dname, 0.0)
        if acc <= 0:
            logger.debug("  Skipping %s (no accuracy in CSV or acc=0)", dname)
            continue
        if min_threshold > 0 and acc < min_threshold:
            logger.info("  Skipping %s (acc=%.4f < threshold %.4f)", dname, acc, min_threshold)
            continue
        raw.append((acc, dname, ckpt_path))

    if not raw:
        logger.warning("No teachers with positive accuracy found in the CSV.")
        return [], [], []

    # Dedup by parsed model name — keep highest accuracy per model
    best_by_model: Dict[str, Tuple[float, str, str]] = {}
    for acc, dname, ckpt in raw:
        mname = _parse_model_name(dname)
        if mname not in best_by_model or acc > best_by_model[mname][0]:
            best_by_model[mname] = (acc, dname, ckpt)

    scored = list(best_by_model.values())
    scored.sort(key=lambda t: t[0], reverse=True)

    total_acc = sum(t[0] for t in scored)
    teacher_names: List[str] = []
    checkpoint_paths: List[str] = []
    teacher_weights: List[float] = []

    logger.info("─" * 60)
    logger.info("📡  Auto-discovered teachers (filtered + dedup'd, weighted by Float32_Accuracy)")
    logger.info("  Student baseline: %s (acc=%.4f, threshold=%.4f)",
                student_model or "?",
                student_acc if student_acc is not None else 0.0,
                min_threshold)
    logger.info("─" * 60)
    for acc, dname, ckpt in scored:
        model_name = _parse_model_name(dname)
        weight = acc / total_acc
        teacher_names.append(model_name)
        checkpoint_paths.append(ckpt)
        teacher_weights.append(round(weight, 6))
        logger.info("  %-20s  acc=%.4f  weight=%.6f  →  %s", model_name, acc, weight, dname)
    logger.info("  (sum weight = %.4f)", sum(teacher_weights))
    logger.info("─" * 60)

    return teacher_names, checkpoint_paths, teacher_weights


# ---------------------------------------------------------------------------
# Full distillation pipeline
# ---------------------------------------------------------------------------

def run_distillation_pipeline(
    teacher_types: List[str] = ["v16"],
    student_variant: str = "v30_medium",
    num_classes: int = 10,
    color_mode: str = "gray",
    teacher_color: Optional[str] = None,
    # Teacher training
    teacher_epochs: int = 50,
    teacher_lr: float = 1e-3,
    teacher_pretrained: bool = True,
    teacher_freeze_backbone: bool = False,
    teacher_checkpoints: Optional[List[str]] = None,
    teacher_weights: Optional[List[float]] = None,
    # Student distillation
    student_epochs: int = 50,
    student_lr: float = 1e-3,
    temperature: float = 4.0,
    alpha: float = 0.7,
    mode: str = "soft",
    use_progressive: bool = False,
    student_checkpoint: Optional[str] = None,
    # Infrastructure
    batch_size: int = 32,
    checkpoint_dir: str = "checkpoints",
    output_dir: Optional[str] = None,
    export_quantized: bool = True,
    use_tqt: bool = False,
    target_hardware: str = "esp32",
    auto_teachers: bool = False,
    exclude_self: bool = False,
) -> Dict[str, Any]:
    """
    End-to-end distillation pipeline.

    1. Load data via the project's multi-source loader.
    2. Load / train teacher.
    3. Distill student.
    4. Evaluate and compare.
    5. Export student as TFLite (quantized).
    6. Save JSON results.

    Returns:
        results dict with teacher + student metrics and paths.
    """
    # ── Auto-discover teachers (if enabled and no explicit paths given) ────
    if auto_teachers and not teacher_checkpoints:
        # Exclude student's own model from discovery ONLY if --exclude-self is set
        _exclude = student_variant if exclude_self else ""
        discovered_names, discovered_ckpts, discovered_weights = discover_teachers(
            num_classes=num_classes,
            color_mode=color_mode,
            exclude_model=_exclude,
            student_model=student_variant,
        )
        if discovered_names:
            teacher_types = discovered_names
            teacher_checkpoints = discovered_ckpts
            teacher_weights = discovered_weights
            logger.info("Using auto-discovered teachers with proportional accuracy weights.")
            
            # If self-distillation is enabled, look for student's own checkpoint
            if not exclude_self and _canonical_model_name(student_variant) not in discovered_names:
                try:
                    from utils.retrain_with_teacher import find_best_checkpoint
                    student_ckpt = find_best_checkpoint(student_variant, num_classes, color_mode)
                    if student_ckpt and os.path.exists(student_ckpt):
                        teacher_types = list(discovered_names) + [student_variant]
                        teacher_checkpoints = list(discovered_ckpts) + [student_ckpt]
                        # Weight proportional to its accuracy (0.5 fallback if CSV missing)
                        self_weight = 0.5
                        teacher_weights = list(discovered_weights) + [self_weight]
                        logger.info(f"   + Added {student_variant} as self-teacher (checkpoint: {student_ckpt})")
                except Exception:
                    pass
            
            # Refresh accuracy weights proportionally
            if teacher_weights:
                total_w = sum(teacher_weights)
                if total_w > 0:
                    teacher_weights = [w / total_w for w in teacher_weights]
        else:
            logger.warning("auto_teachers enabled but no teachers found — falling back to --teacher list.")

    # ── Apply --exclude-self to the final list, however it was built ───────
    if exclude_self:
        keep = [
            i for i, t in enumerate(teacher_types)
            if _canonical_model_name(t) != _canonical_model_name(student_variant)
        ]
        if not keep:
            raise ValueError("--exclude-self removed every teacher; name at least one other model.")
        if len(keep) < len(teacher_types):
            logger.info(f"--exclude-self: removing {student_variant} from the teachers.")
            if teacher_checkpoints:
                teacher_checkpoints = [teacher_checkpoints[i] for i in keep if i < len(teacher_checkpoints)]
            if teacher_weights:
                teacher_weights = [teacher_weights[i] for i in keep if i < len(teacher_weights)]
                total_w = sum(teacher_weights)
                if total_w > 0:
                    teacher_weights = [w / total_w for w in teacher_weights]
            teacher_types = [teacher_types[i] for i in keep]

    # ── Output directory ───────────────────────────────────────────────────
    teacher_type_str = "+".join(teacher_types)

    if output_dir is None:
        color_label = color_mode.upper()
        timestamp   = datetime.now().strftime("%m%d_%H%M")
        
        # Determine quantization suffix for student
        if use_tqt:
            quant_suffix = "TQT"
        elif getattr(params, 'USE_QAT', False):
            quant_suffix = "QAT"
        elif getattr(params, 'ESP_DL_QUANTIZE', False):
            quant_suffix = "INT8"
        else:
            quant_suffix = "UINT8"
            
        # Determine logits vs softmax suffix
        activation_suffix = "LOGITS" if getattr(params, 'USE_LOGITS', False) else "SOFTMAX"

        # Pattern: distilled_[student]_[classes]_[color]_[quantization]_[activation]_[timestamp]
        run_folder = f"distilled_{student_variant}_{num_classes}cls_{color_label}_{quant_suffix}_{activation_suffix}_{timestamp}"
        output_dir = os.path.join("exported_models", f"{num_classes}cls_{color_label}", run_folder)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Use output_dir for checkpoints to keep things contained
    actual_checkpoint_dir = output_dir
    os.makedirs(actual_checkpoint_dir, exist_ok=True)
    
    # Path where Keras/TFLite models will be saved (flat like train.py)
    export_path = os.path.join(output_dir, student_variant)

    logger.info("=" * 60)
    logger.info("🚀 Starting Distillation Pipeline")
    logger.info(f"   Teachers: {teacher_type_str}  →  Student: {student_variant}")
    logger.info(f"   Classes:  {num_classes}   |  Color: {color_mode.upper()}")
    logger.info(f"   Mode:     {mode}          |  T={temperature}  α={alpha}")
    logger.info("=" * 60)

    # ── 1. Load data ───────────────────────────────────────────────────────
    x_train, y_train, x_val, y_val, x_test, y_test = load_distillation_data(
        num_classes=num_classes,
        color_mode=color_mode,
    )

    # ── 2. Teacher ────────────────────────────────────────────────────────
    teacher_color = teacher_color or color_mode
    teacher_channels = 1 if teacher_color == "gray" else 3
    teacher_input_shape = (params.INPUT_HEIGHT, params.INPUT_WIDTH, teacher_channels)

    loaded_teachers = []
    
    # Track per-teacher accuracies for AdaptiveEnsembleTeacher
    teacher_accuracy_list: List[float] = []
    # Detect if one of the teachers matches the student (self-distillation)
    self_teacher_idx: Optional[int] = None
    
    # Flags and caching for dataset loading
    teacher_data_loaded = False
    x_train_teacher, y_train_teacher, x_val_teacher, y_val_teacher = None, None, None, None
    
    for i, t_type in enumerate(teacher_types):
        t_checkpoint = teacher_checkpoints[i] if teacher_checkpoints and i < len(teacher_checkpoints) else None
        
        # Auto-find checkpoint if not provided
        if not t_checkpoint:
            from utils.retrain_with_teacher import find_best_checkpoint
            t_checkpoint = find_best_checkpoint(t_type, num_classes, teacher_color)
        
        if t_checkpoint and os.path.exists(t_checkpoint):
            logger.info(f"Loading teacher {t_type} from: {t_checkpoint}")
            t_model = load_teacher_from_checkpoint(
                model_name=t_type,
                checkpoint_path=t_checkpoint,
                num_classes=num_classes,
                input_shape=teacher_input_shape,
            )
        else:
            # CRITICAL FIX: Load proper data for teacher training
            logger.info(f"Training teacher {t_type} from scratch...")
            
            # Load data in teacher's color mode only once if needed
            if not teacher_data_loaded:
                x_train_teacher, y_train_teacher, x_val_teacher, y_val_teacher, _, _ = load_distillation_data(
                    num_classes=num_classes,
                    color_mode=teacher_color,  # Use teacher's color mode
                )
                teacher_data_loaded = True
            
            t_model = train_teacher(
                teacher_type=t_type,
                num_classes=num_classes,
                color_mode=teacher_color,  # Use teacher's color mode
                x_train=x_train_teacher,
                y_train=y_train_teacher,
                x_val=x_val_teacher,
                y_val=y_val_teacher,
                epochs=teacher_epochs,
                batch_size=batch_size,
                learning_rate=teacher_lr,
                checkpoint_dir=checkpoint_dir,
                pretrained=teacher_pretrained,
                freeze_backbone=teacher_freeze_backbone,
            )

        # Freeze teacher for distillation
        t_model = freeze_teacher_model(t_model)
        loaded_teachers.append(t_model)

        # ── Check if this teacher matches the student (self-distillation) ──
        if _canonical_model_name(t_type) == _canonical_model_name(student_variant):
            if self_teacher_idx is None:
                self_teacher_idx = len(loaded_teachers) - 1
                logger.info(f"🔁 Self-distillation detected: teacher {t_type} (idx={self_teacher_idx}) matches student {student_variant}")
            else:
                logger.info(f"  (duplicate self-teacher match for {t_type}, keeping first at idx={self_teacher_idx})")

        # ── Track accuracy ──────────────────────────────────────────────────
        try:
            preds = t_model.predict(x_test[:500], verbose=0)
            acc = float(np.mean(np.argmax(preds, axis=1) == y_test[:500]))
            teacher_accuracy_list.append(acc)
            logger.info(f"  Teacher {t_type} approx accuracy: {acc:.4f}")
        except Exception:
            # Fallback: proportional weight from CSV weights
            if teacher_weights and i < len(teacher_weights):
                teacher_accuracy_list.append(float(teacher_weights[i]))
            else:
                teacher_accuracy_list.append(0.5)
                logger.warning(f"  Could not evaluate teacher {t_type} accuracy, using 0.5 fallback")

    if len(loaded_teachers) > 1:
        adaptive = dist_cfg.ENSEMBLE_PER_TEACHER_TEMPERATURE
        if adaptive:
            logger.info("🎯 Using AdaptiveEnsembleTeacher with per-teacher temperature scaling...")
            # --temperature is used as the base temperature; AdaptiveEnsembleTeacher
            # uses config defaults unless explicitly passed.
            teacher = AdaptiveEnsembleTeacher(
                teachers=loaded_teachers,
                teacher_accuracies=teacher_accuracy_list,
                teacher_weights=teacher_weights,
                self_teacher_idx=self_teacher_idx,
                temperature=temperature,
            )
        else:
            teacher = EnsembleTeacher(loaded_teachers, teacher_weights=teacher_weights)
        teacher_size = sum(get_model_size_kb(t) for t in loaded_teachers)
    else:
        teacher = loaded_teachers[0]
        teacher_size = get_model_size_kb(teacher)

    # CRITICAL: Verify teacher is working
    logger.info("Verifying teacher ensemble...")
    dummy_input = tf.zeros((1, params.INPUT_HEIGHT, params.INPUT_WIDTH, 1 if teacher_color == "gray" else 3))
    dummy_output = teacher(dummy_input)
    logger.info(f"Teacher output shape: {dummy_output.shape}")
    
    # Quick sanity check on a small batch
    teacher_preds = teacher.predict(x_test[:32], verbose=0)
    teacher_acc = np.mean(np.argmax(teacher_preds, axis=1) == y_test[:32])
    logger.info(f"Teacher sanity check accuracy (32 samples): {teacher_acc:.4f}")
    if teacher_acc < 0.5:
        logger.error("=" * 60)
        logger.error("❌ TEACHER ENSEMBLE IS NOT WORKING CORRECTLY!")
        logger.error(f"Teacher accuracy: {teacher_acc:.4f} (random for {num_classes} classes is ~{1.0/num_classes:.1%})")
        logger.error("=" * 60)
        logger.error("Possible causes:")
        logger.error("  1. Teacher checkpoints not found or wrong")
        logger.error("  2. Teacher color mode mismatch")
        logger.error("  3. EnsembleTeacher weights not properly loaded")
        logger.error("=" * 60)
        
        # Dump teacher output diagnostics
        logger.error("--- Teacher output diagnostics ---")
        for i, t in enumerate(loaded_teachers):
            logger.error(f"Teacher {i}: name='{t.name}', type={type(t).__name__}")
            try:
                raw = t.predict(x_test[:8], verbose=0)
                if isinstance(raw, list):
                    for j, r in enumerate(raw):
                        logger.error(f"  Output[{j}]: shape={r.shape}, "
                                     f"min={r.min():.4f}, max={r.max():.4f}, "
                                     f"mean={r.mean():.4f}")
                else:
                    logger.error(f"  Output: shape={raw.shape}, "
                                 f"min={raw.min():.4f}, max={raw.max():.4f}, "
                                 f"mean={raw.mean():.4f}")
            except Exception as ee:
                logger.error(f"  Error probing teacher {i}: {ee}")
        
        raise RuntimeError(
            f"Teacher ensemble accuracy is {teacher_acc:.4f} — "
            f"well below random chance ({1.0/num_classes:.1%}). "
            "Aborting distillation. Fix teacher checkpoints and re-run."
        )

    # Quick teacher evaluation
    teacher_metrics = evaluate_distilled_model(teacher, (x_test, y_test))
    logger.info(f"Teacher test accuracy: {teacher_metrics['accuracy']:.4f}")

    # ── Teacher summary log (before training starts) ──────────────────────
    logger.info("")
    logger.info("─" * 70)
    logger.info("🎯  Teachers selected for distillation:")
    logger.info("─" * 70)
    logger.info(f"  {'#':>2}  {'Teacher':<22} {'Acc':>8} {'Weight':>8} {'T':>6}  {'Note'}")
    logger.info("  " + "─" * 66)
    for idx, t_type in enumerate(teacher_types):
        acc = teacher_accuracy_list[idx] if idx < len(teacher_accuracy_list) else 0.0
        w = teacher_weights[idx] if teacher_weights and idx < len(teacher_weights) else 0.0
        # Estimate per-teacher temperature (same logic as AdaptiveEnsembleTeacher)
        if isinstance(teacher, AdaptiveEnsembleTeacher):
            t_val = teacher._teacher_temperatures[idx] if hasattr(teacher, '_teacher_temperatures') else 0.0
        else:
            t_val = temperature  # fallback: user-specified T
        tag = " [SELF]" if (self_teacher_idx is not None and idx == self_teacher_idx) else ""
        logger.info(f"  {idx:>2}  {t_type:<22} {acc:>8.4f} {w:>8.4f} {t_val:>6.2f}{tag}")
    logger.info("─" * 70)
    logger.info("")

    # ── 3. Distill student ────────────────────────────────────────────────
    adaptive_teacher = teacher if isinstance(teacher, AdaptiveEnsembleTeacher) else None
    if adaptive_teacher:
        logger.info("  (AdaptiveEnsembleTeacher detected — will use per-teacher T + self-distillation)")
        
    distiller, hist = train_student_distillation(
        teacher=teacher,
        student_variant=student_variant,
        num_classes=num_classes,
        color_mode=color_mode,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        epochs=student_epochs,
        batch_size=batch_size,
        learning_rate=student_lr,
        temperature=temperature,
        alpha=alpha,
        mode=mode,
        use_progressive=use_progressive,
        checkpoint_dir=actual_checkpoint_dir,
        student_checkpoint=student_checkpoint,
        adaptive_teacher=adaptive_teacher,
    )

    student = distiller.get_student()
    
    # ── 3.5 Validate student model for TQT before further processing ─────
    if use_tqt:
        
        temp_onnx = os.path.join(output_dir, f"{student_variant}_temp.onnx")
        logger.info(f"🔍 Validating student model for TQT compatibility: {temp_onnx}")
        if export_keras_to_onnx(student, temp_onnx, simplify=True):
            if validate_model_for_tqt(temp_onnx):
                logger.info("✅ Student model validated for TQT")
            else:
                logger.warning("⚠️ Student model may have TQT compatibility issues (e.g., unsupported ops)")
        
        # Cleanup temp artifacts if they exist
        if os.path.exists(temp_onnx):
            try: os.remove(temp_onnx)
            except: pass

    # ── 4. Evaluate ───────────────────────────────────────────────────────
    student_metrics = evaluate_distilled_model(student, (x_test, y_test))
    comparison = compare_teacher_student(teacher, student, (x_test, y_test))

    logger.info("\n" + "=" * 60)
    logger.info("📊 DISTILLATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Teacher accuracy:  {teacher_metrics['accuracy']:.4f}")
    logger.info(f"Student accuracy:  {student_metrics['accuracy']:.4f}")
    logger.info(f"Accuracy retention: {comparison['comparison']['accuracy_retention']:.2%}")
    logger.info(f"Compression ratio:  {comparison['comparison']['compression_ratio']:.1f}×")

    # ── 5. Export ─────────────────────────────────────────────────────────
    # Save student artifacts into the output_dir
    export_path = os.path.join(output_dir, student_variant)
    export_errors = []  # raised once everything is saved, so the other targets are still tried
    if export_quantized:
        # ── TQT / ESP-DL Quantitative Pipeline ──
        # When TQT is active, it produces its own TFLite via onnx2tf.
        # Skip the redundant PTQ export to avoid cluttering the output dir
        # with two different TFLites (the PTQ one gets moved to full_models/
        # by organize_output_folder(), causing confusion).
        if use_tqt:
            tflite_path = None
        else:
            # Standard PTQ export (no TQT)
            n_calib = min(1000, len(x_test))
            tflite_path = export_student_for_edge(
                student,
                export_path,
                quantize=True,
                representative_dataset=x_test[:n_calib],
                target_hardware=target_hardware,
            )
            logger.info(f"Student TFLite → {tflite_path}")

        if use_tqt:
            # Loop through all targets if requested
            targets = getattr(params, 'TQT_ALL_TARGETS', [params.TQT_TARGET]) if getattr(params, 'TQT_EXPORT_ALL_TARGETS', False) else [params.TQT_TARGET]
            
            logger.info(f"\n🚀 STARTING TQT PIPELINE FOR TARGETS: {', '.join(targets)}")
            
            onnx_path = os.path.join(output_dir, f"{student_variant}.onnx")
            
            # CRITICAL: Simplify MUST be True to avoid -11 crashes in esp-ppq
            if export_keras_to_onnx(student, onnx_path, simplify=True):
                for target_soc in targets:
                    logger.info(f"\n⚙️ Quantizing for target: {target_soc}...")
                    cmd = [
                        sys.executable, "quantize_espdl.py",
                        "--model", student_variant,
                        "--onnx", os.path.abspath(onnx_path),
                        "--output", os.path.abspath(output_dir),
                        "--bits", str(params.TQT_NUM_BITS),
                        "--target", target_soc,
                        "--classes", str(params.NB_CLASSES),
                        "--color", color_mode.lower(),
                        "--steps", str(params.TQT_STEPS),
                        "--lr", str(params.TQT_LR),
                        "--device", params.TQT_COLLECTING_DEVICE,
                        "--calib_steps", str(params.TQT_CALIB_STEPS),
                        "--skip_onnx_export",
                        "--tflite" # Student models ALWAYS want the TFLite scale-preserved version
                    ]

                    if getattr(params, 'TQT_IS_WEIGHT_TRAINABLE', False):
                        cmd.append("--tune_weights")
                    
                    logger.info(f"   Executing TQT command: {' '.join(cmd)}")
                    try:
                        # CRITICAL FIX for exit code -11: Hide GPU from child if running on CPU
                        env = os.environ.copy()
                        if params.TQT_COLLECTING_DEVICE == "cpu":
                            env["CUDA_VISIBLE_DEVICES"] = ""

                        subprocess.run(cmd, check=True, env=env)
                        logger.info(f"✅ TQT Pipeline finished successfully for {target_soc}")
                    except subprocess.CalledProcessError as e:
                        logger.error(f"❌ TQT Pipeline failed for {target_soc} with exit code {e.returncode}")
                        export_errors.append(f"the {target_soc} export failed with exit code {e.returncode}")
                    except Exception as e:
                        logger.error(f"❌ TQT Pipeline error for {target_soc}: {e}")
                        export_errors.append(f"the {target_soc} export failed: {e}")
            else:
                logger.error("❌ TQT Pipeline aborted: Student ONNX export failed")
                export_errors.append("the ONNX export for TQT failed")

    else:
        student.save(f"{export_path}.keras")
        tflite_path = None

    # ── 6. Save results ───────────────────────────────────────────────────
    results = {
        "export_errors": export_errors,
        "teacher": {
            "type":     teacher_type_str,
            "accuracy": teacher_metrics["accuracy"],
            "size_kb":  teacher_size,
        },
        "student": {
            "type":        student_variant,
            "accuracy":    student_metrics["accuracy"],
            "size_kb":     get_model_size_kb(student),
            "tflite_path": tflite_path,
        },
        "distillation": {
            "mode":             mode,
            "temperature":      temperature,
            "alpha":            alpha,
            "use_progressive":  use_progressive,
        },
        "comparison": comparison["comparison"],
        "training": {
            "num_classes":  num_classes,
            "color_mode":   color_mode,
            "batch_size":   batch_size,
            "teacher_lr":   teacher_lr,
            "student_lr":   student_lr,
            "input_shape":  list(params.INPUT_SHAPE),
        },
        "timestamp": datetime.now().isoformat(),
    }

    # Save training report / summary into output_dir (like train.py)
    results_path = os.path.join(
        output_dir,
        f"distillation_{teacher_type_str}_to_{student_variant}_{num_classes}cls.json"
    )
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Save alias for parity with train.py
    with open(os.path.join(output_dir, "training_config.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # ── 7. Generate Training Resume (parity with train.py) ───────────────
    
    # Save standard best_model.keras in the root
    student.save(os.path.join(output_dir, "best_model.keras"))
    
    # Save model summary
    save_model_summary_to_file(student, output_dir)
    
    # Copy logs/plots from checkpoint_dir IF they are not already in output_dir
    if checkpoint_dir != output_dir:
        for file in ["training_history.png", "training_log.csv"]:
            src = os.path.join(checkpoint_dir, file)
            dst = os.path.join(output_dir, file)
            if os.path.exists(src) and src != dst:
                shutil.copy(src, dst)

    # Generate Confusion Matrix (wrap in try/except for safety)
    try:
        analysis_dir = os.path.join(output_dir, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)
        analyze_confusion_matrix(student, x_test, y_test, save_path=analysis_dir)
    except Exception as e:
        logger.warning(f"⚠️ Could not generate confusion matrix: {e}")

    # Generate Detailed Training plot from CSV if possible
    try:
        csv_log = os.path.join(output_dir, "training_log.csv")
        if os.path.exists(csv_log):
            analyze_training_history(csv_log, save_path=analysis_dir)
    except Exception as e:
        logger.warning(f"⚠️ Could not generate training history plot: {e}")

    # ── 8. Full QAT Verification ──
    try:
        if export_quantized:
            tflite_path = results['student'].get('tflite_path')
            if tflite_path and os.path.exists(tflite_path):
                qat_report = verify_tflite_full_qat(tflite_path, debug=True)
                if qat_report:
                    results['student']['qat_verification'] = qat_report
                    if qat_report['is_full_qat']:
                        logger.info("✅ TFLite QAT Verification: Model is FULL QAT (integer only)")
                    else:
                        logger.warning("⚠️ TFLite QAT Verification: Model may NOT be full QAT (float ops detected)")
                        logger.warning(f"   I/O: {qat_report['input_dtype']} / {qat_report['output_dtype']}")
                        logger.warning(f"   Quantized tensors: {qat_report['quantization_ratio']:.1%} of total")
                else:
                    logger.warning("⚠️ Could not perform QAT verification")
            else:
                 logger.warning(f"⚠️ TFLite path (to verify) not found: {tflite_path}")

    except Exception as e:
        logger.warning(f"⚠️ QAT status verification failed: {e}")
        
    logger.info(f"Results saved → {results_path}")
    
    if export_errors:
        raise RuntimeError(f"{'; '.join(export_errors)}. The student is saved in {output_dir}, "
                           "but it does not have all of its deployment files.")
    return results