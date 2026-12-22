"""
Utility functions for model distillation.
Includes helper functions for loading models, exporting, and evaluation.
"""

import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

import config as params

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_tflite_interpreter(model_path):
    """
    Centralized way to create a TFLite interpreter with the correct options.
    Specifically, it disables default delegates like XNNPACK which can
    silently fail on non-XNNPACK compatible models (like TFLM on ESP32).
    """
    kwargs = {"model_path": str(model_path)}
    # Disable XNNPACK which causes silent failures on non-XNNPACK targets
    kwargs["experimental_op_resolver_type"] = (
        tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    )
    interp = tf.lite.Interpreter(**kwargs)
    interp.allocate_tensors()
    return interp


def freeze_teacher_model(teacher: tf.keras.Model) -> tf.keras.Model:
    """
    Freeze teacher model for distillation.
    
    Args:
        teacher: Teacher model to freeze
    
    Returns:
        Frozen teacher model
    """
    teacher.trainable = False
    for layer in teacher.layers:
        layer.trainable = False
    
    logger.info(f"Teacher model frozen: {teacher.name}")
    return teacher


def get_model_size_kb(model: tf.keras.Model) -> float:
    """
    Get model size in KB after potential quantization.
    
    Args:
        model: Keras model
    
    Returns:
        Estimated model size in kilobytes
    """
    # Count total parameters
    total_params = model.count_params()
    
    # FP32 size
    fp32_size_bytes = total_params * 4
    
    # INT8 quantization reduces size by ~4x
    int8_size_bytes = fp32_size_bytes / 4
    
    return int8_size_bytes / 1024


def export_student_for_edge(
    student: tf.keras.Model,
    export_path: str,
    quantize: bool = True,
    representative_dataset: Optional[tf.data.Dataset] = None,
    target_hardware: str = "esp32"
) -> str:
    """
    Export student model for edge deployment.
    
    Args:
        student: Trained student model
        export_path: Path to save the model
        quantize: Apply post-training quantization
        representative_dataset: Dataset for quantization calibration
        target_hardware: Target hardware ('esp32', 'raspberry_pi', 'generic')
    
    Returns:
        Path to exported model
    """
    os.makedirs(os.path.dirname(export_path), exist_ok=True)
    
    # Convert to TensorFlow Lite
    # NOTE: Do NOT clone the model here. clone_model() can silently break the
    # computation graph for complex architectures (EfficientNet backbones, custom
    # layers), producing a TFLite model with garbage outputs despite the Keras
    # model being perfectly accurate. The student passed in already has the correct
    # best weights restored by EarlyStopping(restore_best_weights=True).

    # 1. Build representative dataset generator (shared by both conversion attempts)
    def _make_rep_gen(rep_data):
        """Create a representative dataset generator from a numpy array."""
        # Increase calibration samples - 100 was too few for some models
        n_samples = getattr(params, 'QUANTIZE_NUM_SAMPLES', 1000)
        n = min(n_samples, len(rep_data))
        def _gen():
            for i in range(n):
                yield [rep_data[i:i+1].astype(np.float32)]
        return _gen

    def _make_dummy_gen(model):
        """Create a dummy representative dataset generator from model input shape."""
        shape = list(model.input_shape if not isinstance(model.input_shape, list)
                     else model.input_shape[0])
        shape[0] = 1
        n_samples = getattr(params, 'QUANTIZE_NUM_SAMPLES', 1000)
        def _gen():
            for _ in range(min(500, n_samples)):
                yield [np.random.uniform(0.0, 1.0, size=shape).astype(np.float32)]
        return _gen

    rep_gen = None
    if quantize:
        if representative_dataset is not None:
            if isinstance(representative_dataset, np.ndarray):
                rep_gen = _make_rep_gen(representative_dataset)
            else:
                rep_gen = lambda: representative_dataset
        else:
            rep_gen = _make_dummy_gen(student)

    def _build_converter(input_type=None, output_type=None, ops=None):
        conv = tf.lite.TFLiteConverter.from_keras_model(student)
        # Prevent XNNPACK delegate from being baked into the model (not supported in TFLite Micro)
        # USE_TFLITE_BUILTINS_INT8_ONLY is the strongest override — forces INT8-only
        if getattr(params, 'USE_TFLITE_BUILTINS_INT8_ONLY', False):
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        elif getattr(params, 'DISABLE_XNNPACK', True):
            if ops:
                conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS] + list(ops)
            else:
                conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        if quantize:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            if ops and not getattr(params, 'DISABLE_XNNPACK', True) and not getattr(params, 'USE_TFLITE_BUILTINS_INT8_ONLY', False):
                conv.target_spec.supported_ops = ops
            if input_type:
                conv.inference_input_type = input_type
            if output_type:
                conv.inference_output_type = output_type
            if rep_gen:
                conv.representative_dataset = rep_gen
        return conv

    def _validate_no_delegates(tflite_model, model_name="model"):
        """Validate that the TFLite model has no XNNPACK delegates baked in."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".tflite", delete=False) as f:
            f.write(tflite_model)
            tmp_path = f.name
        try:
            interp = tf.lite.Interpreter(
                model_path=tmp_path,
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            )
            interp.allocate_tensors()
            logger.info(f"✅ [{model_name}] No delegates — TFLite Micro compatible")
        except Exception as e:
            logger.error(f"❌ [{model_name}] Delegate validation FAILED: {e}")
            raise
        finally:
            os.unlink(tmp_path)

    tflite_path = f"{export_path}.tflite"

    if quantize and target_hardware == "esp32":
        # Full integer quantization (INT8 I/O) for ESP-DL / TFLite Micro.
        # NOTE: We now respect params.ESP_DL_QUANTIZE for input/output types
        # to ensure consistency with preprocessing logic.
        input_type = tf.int8 if getattr(params, 'ESP_DL_QUANTIZE', False) else tf.uint8
        output_type = tf.int8 if getattr(params, 'ESP_DL_QUANTIZE', False) else tf.uint8
        
        logger.info(f"Applying full INT8 quantization for {target_hardware} (I/O: {input_type.name})")
        conv = _build_converter(
            input_type=input_type, output_type=output_type,
            ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
        )
        assert conv.target_spec.supported_ops == [tf.lite.OpsSet.TFLITE_BUILTINS_INT8], \
            f"Expected TFLITE_BUILTINS_INT8, got {conv.target_spec.supported_ops}"
        tflite_model = conv.convert()
        _validate_no_delegates(tflite_model, f"{os.path.basename(export_path)}_esp32")
    elif quantize:
        conv = _build_converter(ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8])
        assert conv.target_spec.supported_ops == [tf.lite.OpsSet.TFLITE_BUILTINS_INT8], \
            f"Expected TFLITE_BUILTINS_INT8, got {conv.target_spec.supported_ops}"
        tflite_model = conv.convert()
        _validate_no_delegates(tflite_model, os.path.basename(export_path))
    else:
        tflite_model = _build_converter().convert()

    # Save TFLite
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)

    # Also save keras for compatibility
    keras_path = os.path.join(os.path.dirname(export_path), "best_model.keras")
    student.save(keras_path)

    size_kb = os.path.getsize(tflite_path) / 1024
    logger.info(f"Exported student to {tflite_path} ({size_kb:.1f} KB)")

    return tflite_path


def evaluate_distilled_model(
    model: tf.keras.Model,
    test_data: Tuple[np.ndarray, np.ndarray],
    batch_size: int = 64
) -> Dict[str, float]:
    """
    Evaluate distilled model on test data.
    
    Args:
        model: Model to evaluate
        test_data: Tuple of (x_test, y_test)
        batch_size: Batch size for evaluation
    
    Returns:
        Dictionary with evaluation metrics
    """
    x_test, y_test = test_data
    
    # Check if model is an EnsembleTeacher wrapper
    if hasattr(model, 'teachers'):  # EnsembleTeacher
        logger.info("Evaluating ensemble teacher...")
        try:
            logits = model.predict(x_test, batch_size=batch_size, verbose=0)
        except:
            # Fallback: evaluate each teacher separately
            all_preds = []
            for teacher in model.teachers:
                preds = teacher.predict(x_test, batch_size=batch_size, verbose=0)
                all_preds.append(preds)
            # Weighted average
            logits = np.average(all_preds, weights=model.teacher_weights, axis=0)
    else:
        logits = model.predict(x_test, batch_size=batch_size, verbose=0)
        
    predictions = np.argmax(logits, axis=1)
    
    # Calculate metrics
    accuracy = np.mean(predictions == y_test)
    
    # Per-class accuracy
    num_classes = logits.shape[1]
    per_class_accuracy = {}
    for c in range(num_classes):
        mask = y_test == c
        if np.sum(mask) > 0:
            per_class_accuracy[f"class_{c}"] = np.mean(predictions[mask] == y_test[mask])
    
    return {
        'accuracy': float(accuracy),
        'per_class_accuracy': per_class_accuracy
    }


def compare_teacher_student(
    teacher: tf.keras.Model,
    student: tf.keras.Model,
    test_data: Tuple[np.ndarray, np.ndarray],
    batch_size: int = 64
) -> Dict[str, Any]:
    """
    Compare teacher and student performance.
    
    Args:
        teacher: Teacher model
        student: Student model
        test_data: Tuple of (x_test, y_test)
        batch_size: Batch size for evaluation
    
    Returns:
        Comparison dictionary
    """
    teacher_metrics = evaluate_distilled_model(teacher, test_data, batch_size)
    student_metrics = evaluate_distilled_model(student, test_data, batch_size)
    
    teacher_size = get_model_size_kb(teacher)
    student_size = get_model_size_kb(student)
    
    accuracy_drop = teacher_metrics['accuracy'] - student_metrics['accuracy']
    size_ratio = teacher_size / student_size if student_size > 0 else 0
    
    return {
        'teacher': {
            'accuracy': teacher_metrics['accuracy'],
            'size_kb': teacher_size,
            'per_class_accuracy': teacher_metrics['per_class_accuracy']
        },
        'student': {
            'accuracy': student_metrics['accuracy'],
            'size_kb': student_size,
            'per_class_accuracy': student_metrics['per_class_accuracy']
        },
        'comparison': {
            'accuracy_drop': accuracy_drop,
            'size_ratio': size_ratio,
            'compression_ratio': size_ratio,
            'accuracy_retention': student_metrics['accuracy'] / teacher_metrics['accuracy'] if teacher_metrics['accuracy'] > 0 else 0
        }
    }


def save_distillation_results(
    results: Dict[str, Any],
    save_path: str,
    model_name: str,
    student_variant: str,
    num_classes: int
) -> None:
    """
    Save distillation results to JSON file.
    
    Args:
        results: Results dictionary
        save_path: Path to save results
        model_name: Name of the model
        student_variant: Student variant name
        num_classes: Number of classes
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    output = {
        'model_name': model_name,
        'student_variant': student_variant,
        'num_classes': num_classes,
        'timestamp': str(tf.timestamp().numpy()),
        **results
    }
    
    with open(save_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    logger.info(f"Results saved to {save_path}")


def load_distilled_model(
    model_path: str,
    is_tflite: bool = False
) -> Union[tf.keras.Model, tf.lite.Interpreter]:
    """
    Load distilled model for inference.
    
    Args:
        model_path: Path to model file
        is_tflite: Whether model is in TFLite format
    
    Returns:
        Loaded model or interpreter
    """
    if is_tflite:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return interpreter
    else:
        return tf.keras.models.load_model(model_path)


def create_temperature_schedule(
    schedule_type: str = "linear",
    initial_temp: float = 8.0,
    final_temp: float = 2.0,
    total_epochs: int = 50
) -> Callable:
    """
    Create temperature schedule function.
    
    Args:
        schedule_type: Type of schedule ('linear', 'exponential', 'cosine')
        initial_temp: Initial temperature
        final_temp: Final temperature
        total_epochs: Total training epochs
    
    Returns:
        Temperature schedule function
    """
    if schedule_type == "linear":
        def linear_schedule(epoch):
            progress = min(1.0, epoch / total_epochs)
            return initial_temp * (1 - progress) + final_temp * progress
        return linear_schedule
    
    elif schedule_type == "exponential":
        def exponential_schedule(epoch):
            progress = min(1.0, epoch / total_epochs)
            return initial_temp * np.exp(-progress * np.log(initial_temp / final_temp))
        return exponential_schedule
    
    elif schedule_type == "cosine":
        def cosine_schedule(epoch):
            progress = min(1.0, epoch / total_epochs)
            return final_temp + (initial_temp - final_temp) * (1 + np.cos(np.pi * progress)) / 2
        return cosine_schedule
    
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")


def load_teacher_from_checkpoint(
    model_name: str,
    checkpoint_path: str,
    num_classes: int,
    input_shape: tuple,
    timeout: int = 300,
) -> tf.keras.Model:
    """
    Load a teacher model from a saved ``best_model.keras`` checkpoint.

    Strategy:
        1. Try ``tf.keras.models.load_model(checkpoint_path)`` directly.
           The .keras format stores full architecture + weights, so there is
           zero risk of shape mismatch (unlike the old subprocess approach
           that rebuilt the architecture from source code).
        2. On failure (e.g. ``free(): invalid pointer`` on old CUDA), fall
           back to the subprocess pipeline via ``convert_teacher_checkpoints.py``.

    Args:
        model_name: Teacher model name (for logging / fallback).
        checkpoint_path: Path to ``best_model.keras``.
        num_classes, input_shape: Used only by the subprocess fallback.
        timeout: Subprocess timeout in seconds (default 300).

    Returns:
        A Keras model with the teacher architecture and loaded weights.
    """
    # v28/v29 custom layers can abort the whole process (free(): invalid pointer)
    # when loaded here. That is not a Python exception, so never try it.
    short_name = model_name.replace("digit_recognizer_", "")

    # ── Fast path: load_model from .keras (architecture + weights atomically) ──
    try:
        if short_name in ("v28", "v29"):
            raise RuntimeError("direct load is unsafe for this model")
        logger.info(f"Attempting direct load_model from {checkpoint_path}")
        t_model = tf.keras.models.load_model(checkpoint_path, compile=False)
        # Quick sanity: verify output shape matches expected number of classes
        dummy = t_model(tf.zeros((1,) + tuple(t_model.input_shape[1:])))
        if dummy.shape[-1] != num_classes:
            logger.warning(
                f"Loaded teacher has {dummy.shape[-1]} classes, expected {num_classes}. "
                "Falling back to subprocess approach."
            )
            raise ValueError("Class count mismatch")
        logger.info(f"✅ Teacher {model_name} loaded directly from .keras")
        return t_model
    except Exception as exc:
        logger.warning(
            f"Direct load_model failed for {model_name}: {exc}. "
            "Falling back to subprocess convert_teacher_checkpoints."
        )

    # ── Fallback: subprocess convert (avoids CUDA free(): invalid pointer) ─────
    from models.model_factory import create_model_by_name

    with tempfile.TemporaryDirectory() as _tmpdir:
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    os.path.join(
                        os.path.dirname(__file__),
                        "convert_teacher_checkpoints.py",
                    ),
                    model_name,
                    checkpoint_path,
                    _tmpdir,
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            logger.error(
                f"Teacher conversion timed out for {model_name} "
                f"(limit={timeout}s)"
            )
            if exc.stderr:
                logger.error(f"Partial stderr: {exc.stderr}")
            raise RuntimeError(
                f"Teacher conversion timed out for {model_name} "
                f"(limit={timeout}s)"
            ) from exc

        if result.returncode != 0:
            logger.error(f"Teacher conversion FAILED for {model_name}:")
            logger.error(result.stderr)
            raise RuntimeError(
                f"Teacher conversion failed for {model_name}. "
                f"stderr: {result.stderr}"
            )

        clean_path = result.stdout.strip()
        if not clean_path or not os.path.isfile(clean_path):
            raise RuntimeError(
                f"Teacher conversion produced no output for {model_name}"
            )

        logger.info(f"Teacher weights saved to {clean_path}")
        # Reconstruct architecture from source code, then load weights
        # (avoids TF version serialization conflicts with .keras format)
        t_model = create_model_by_name(
            model_name,
            num_classes=num_classes,
            input_shape=input_shape,
        )
        t_model.load_weights(clean_path)

    return t_model


def create_alpha_schedule(
    schedule_type: str = "linear",
    initial_alpha: float = 0.3,
    final_alpha: float = 0.8,
    total_epochs: int = 50
) -> Callable:
    """
    Create alpha schedule function.
    
    Args:
        schedule_type: Type of schedule ('linear', 'exponential', 'cosine')
        initial_alpha: Initial alpha
        final_alpha: Final alpha
        total_epochs: Total training epochs
    
    Returns:
        Alpha schedule function
    """
    if schedule_type == "linear":
        def linear_schedule(epoch):
            progress = min(1.0, epoch / total_epochs)
            return initial_alpha * (1 - progress) + final_alpha * progress
        return linear_schedule
    
    elif schedule_type == "exponential":
        def exponential_schedule(epoch):
            progress = min(1.0, epoch / total_epochs)
            return initial_alpha * np.exp(progress * np.log(final_alpha / initial_alpha))
        return exponential_schedule
    
    elif schedule_type == "cosine":
        def cosine_schedule(epoch):
            progress = min(1.0, epoch / total_epochs)
            return final_alpha - (final_alpha - initial_alpha) * (1 + np.cos(np.pi * progress)) / 2
        return cosine_schedule
    
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")