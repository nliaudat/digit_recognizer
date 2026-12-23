"""
Knowledge distillation core implementation.

Models can output either raw logits (activation=None) or softmax probabilities, based on:
  - Loss     : SparseCategoricalCrossentropy(from_logits=params.USE_LOGITS)
  - Distill  : KL( teacher_T || student_T ) where targets are temperature-scaled.

Classes
-------
Distiller         – single teacher, fixed temperature / alpha.
ProgressiveDistiller – dynamic temperature + alpha schedule.
EnsembleDistiller – weighted combination of multiple teachers.
"""

import tensorflow as tf
import numpy as np
from typing import Optional, Callable, Dict, Any, Tuple, Union, List
import logging
import config as params
import config.distillation as dist_cfg
from utils.ensemble_teacher import AdaptiveEnsembleTeacher

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DistillationProgressCallback(tf.keras.callbacks.Callback):
    """
    Keras callback to update the distiller's current epoch.
    Crucial for ProgressiveDistiller temperature and alpha scheduling.
    """
    def on_epoch_begin(self, epoch, logs=None):
        if hasattr(self.model, "current_epoch"):
            self.model.current_epoch = epoch
            logger.info(f"Distiller epoch updated to {epoch}")


# ── Helper: detect output format ─────────────────────────────────────
def _detect_teacher_format(model: tf.keras.Model) -> str:
    """
    Detect whether *any* output of *model* is softmax or logits.
    Used by Distiller to normalise teacher outputs to softmax.

    Returns 'softmax', 'logits', or 'unknown'.
    """
    import config as params

    try:
        if "EnsembleTeacher" in str(type(model)):
            return 'softmax'

        outputs = getattr(model, 'outputs', None)
        if outputs is None or not isinstance(outputs, (list, tuple)):
            outputs = [outputs]

        has_logits = False
        for out_tensor in outputs:
            node_layer = None
            if hasattr(out_tensor, 'node') and hasattr(out_tensor.node, 'layer'):
                node_layer = out_tensor.node.layer
            elif hasattr(out_tensor, '_keras_history'):
                node_layer = out_tensor._keras_history[0]

            if node_layer is None:
                continue

            cls_name = node_layer.__class__.__name__
            if "Softmax" in cls_name:
                return 'softmax'

            if hasattr(node_layer, 'activation'):
                act = node_layer.activation
                if act is None:
                    has_logits = True
                    continue
                name = act if isinstance(act, str) else getattr(act, '__name__', '').lower()
                if name == 'softmax':
                    return 'softmax'
                if name == 'linear' or act == tf.keras.activations.linear:
                    has_logits = True
                    continue

        if has_logits:
            return 'logits'

        # Fallback: output name heuristics
        for out_tensor in outputs:
            name = getattr(out_tensor, 'name', '').lower()
            if 'softmax' in name or 'output' in name:
                return 'softmax'

    except Exception:
        pass
    return 'unknown'


def _extract_teacher_probs(model: tf.keras.Model,
                            raw_output) -> tf.Tensor:
    """
    Convert teacher raw output to a single softmax-probability tensor.

    - Multi-output -> pick the softmax head, or softmax the first.
    - Single logits -> apply softmax.
    - Single softmax -> return as-is.
    """
    if isinstance(raw_output, (list, tuple)) and len(raw_output) > 1:
        # Try to find the softmax head
        for t in raw_output:
            name = getattr(t, 'name', '').lower()
            t_t = tf.convert_to_tensor(t)
            if 'softmax' in name or 'output' in name:
                return t_t
        # Fallback: softmax first output
        return tf.nn.softmax(tf.convert_to_tensor(raw_output[0]))
    else:
        t = tf.convert_to_tensor(raw_output if not isinstance(raw_output, (list, tuple)) else raw_output[0])
        fmt = _detect_teacher_format(model)
        if fmt == 'softmax':
            return t
        else:
            return tf.nn.softmax(t)


class Distiller(tf.keras.Model):
    """
    Knowledge distillation wrapper with multiple distillation modes.
    
    Supports:
    - Soft distillation (KL divergence with temperature)
    - Hard distillation (pseudo-labels from teacher)
    - Hybrid distillation (combination of soft and hard)
    - Temperature scheduling
    - Attention transfer (experimental)
    
    Usage:
        distiller = Distiller(student, teacher, temperature=DISTILLATION_TEMPERATURE, alpha=DISTILLATION_ALPHA)
        distiller.compile(optimizer='adam', metrics=['accuracy'])
        distiller.fit(train_data, validation_data=val_data)
    """
    
    def __init__(
        self,
        student: tf.keras.Model,
        teacher: tf.keras.Model,
        temperature: float = dist_cfg.DISTILLATION_TEMPERATURE,
        alpha: float = dist_cfg.DISTILLATION_ALPHA,
        mode: str = dist_cfg.DISTILLATION_MODE,
        use_attention_transfer: bool = False,
        attention_layer_names: Optional[list] = None,
        name: str = "distiller",
        **kwargs
    ):
        """
        Initialize the distiller.
        
        Args:
            student: Student model to train
            teacher: Teacher model (will be frozen)
            temperature: Softening temperature for distillation
            alpha: Balance between hard labels and teacher (0=only teacher, 1=only hard)
            mode: Distillation mode ('soft', 'hard', 'hybrid')
            use_attention_transfer: Enable attention transfer between teacher and student
            attention_layer_names: Names of layers for attention transfer
            name: Name of the distiller model
        """
        super().__init__(name=name, **kwargs)
        
        self.student = student
        self.teacher = teacher
        self.temperature = temperature
        self.alpha = alpha
        self.mode = mode
        self.use_attention_transfer = use_attention_transfer
        self.attention_layer_names = attention_layer_names or []
        
        # Freeze teacher
        self.teacher.trainable = False
        
        # Variables, so that the compiled training step follows a schedule
        self._temperature_var = tf.Variable(float(temperature), trainable=False, dtype=tf.float32)
        self._alpha_var = tf.Variable(float(alpha), trainable=False, dtype=tf.float32)
        self.temperature_schedule: Optional[Callable] = None
        self.current_epoch = 0
        
        # For attention transfer
        self.teacher_attention_maps = None
        self.student_attention_maps = None
        
        # Detect output format for teacher and student
        self.teacher_is_logit = self._is_logit_output(self.teacher)
        self.student_is_logit = self._is_logit_output(self.student)

        logger.info(f"Distiller initialized: mode={mode}, temperature={temperature}, alpha={alpha}")
        logger.info(f"Format detection: teacher_is_logit={self.teacher_is_logit}, student_is_logit={self.student_is_logit}")

        # ── Validate teacher output format ─────────────────────────────
        try:
            dummy_shape = self.teacher.input_shape
            if not isinstance(dummy_shape, list) and None not in dummy_shape[1:]:
                dummy_input = tf.zeros((1,) + dummy_shape[1:], dtype=tf.float32)
                dummy_raw = self.teacher(dummy_input, training=False)
                dummy_probs = _extract_teacher_probs(self.teacher, dummy_raw)
                prob_sum = tf.reduce_sum(dummy_probs, axis=-1)
                mean_sum = tf.reduce_mean(prob_sum).numpy()
                if abs(mean_sum - 1.0) > 0.5:
                    logger.warning(
                        f"⚠️ Teacher output probabilities sum to {mean_sum:.4f} (expected ~1.0). "
                        f"Format detection (teacher_is_logit={self.teacher_is_logit}) may be wrong."
                    )
                else:
                    logger.debug(f"Teacher format validated: prob_sum={mean_sum:.4f}")
        except Exception as e:
            logger.debug(f"Teacher format validation skipped (non-deterministic shape?): {e}")
    
    def compile(
        self,
        optimizer: Union[str, tf.keras.optimizers.Optimizer],
        metrics: Optional[list] = None,
        student_loss_fn: Optional[Callable] = None,
        distillation_loss_fn: Optional[Callable] = None,
        temperature_schedule: Optional[Callable] = None,
        **kwargs
    ):
        """
        Compile the distiller.

        Args:
            optimizer:            Optimizer for the student.
            metrics:              Metrics to track (e.g. ['accuracy']).
            student_loss_fn:      Loss against hard labels
                                  (default: SparseCategoricalCrossentropy, from_logits=params.USE_LOGITS
                                   — matches current global configuration).
            distillation_loss_fn: Loss for distillation (default: KLDivergence).
            temperature_schedule: Callable(epoch) → float, for dynamic temperature.
        """
        self.student_loss_tracker = tf.keras.metrics.Mean(name="student_loss")
        self.distill_loss_tracker = tf.keras.metrics.Mean(name="distill_loss")

        super().compile(
            optimizer=optimizer,
            metrics=metrics or [],
            loss=None,  # We handle loss manually in train_step/test_step
            **kwargs
        )

        # Configure loss based on global params.USE_LOGITS
        self.student_loss_fn = student_loss_fn or tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=params.USE_LOGITS, name="student_loss"
        )
        self.distillation_loss_fn = distillation_loss_fn or tf.keras.losses.KLDivergence(
            name="distill_loss"
        )
        self.temperature_schedule = temperature_schedule
        self.current_epoch = self.current_epoch   # apply the schedule

        logger.info(f"Distiller compiled with optimizer={optimizer}")
    
    @property
    def current_epoch(self) -> int:
        return self._epoch

    @current_epoch.setter
    def current_epoch(self, epoch: int):
        """Set by DistillationProgressCallback at the start of each epoch."""
        self._epoch = epoch
        self._apply_schedule()

    def _apply_schedule(self):
        """Copy this epoch's temperature and alpha into the variables the steps read."""
        if self.temperature_schedule:
            self.temperature = float(self.temperature_schedule(self._epoch))
        self._temperature_var.assign(float(self.temperature))
        self._alpha_var.assign(float(self.alpha))

    def _teacher_targets(self, x: tf.Tensor) -> tf.Tensor:
        """Teacher probabilities for a batch of student inputs, before any temperature."""
        return _extract_teacher_probs(self.teacher, self.teacher(x, training=False))

    def _distillation_loss(self, x: tf.Tensor, student_out: tf.Tensor) -> tf.Tensor:
        return self._compute_distillation_loss(
            self._teacher_targets(x), student_out, self._temperature_var)

    def _batch_losses(self, x, y, student_out):
        """(combined, hard-label, distillation) loss of a batch."""
        student_loss = self.student_loss_fn(y, student_out)
        distill_loss = self._distillation_loss(x, student_out)
        loss = self._alpha_var * student_loss + (1 - self._alpha_var) * distill_loss
        return loss, student_loss, distill_loss

    def _track(self, x, y, student_out, losses) -> Dict[str, tf.Tensor]:
        """Update every metric; Keras then reports averages over the whole epoch.

        Only metrics may be returned: with any other key, Keras reports the values
        of the last batch instead.
        """
        loss, student_loss, distill_loss = losses
        self._loss_tracker.update_state(loss)
        self.student_loss_tracker.update_state(student_loss)
        self.distill_loss_tracker.update_state(distill_loss)
        return self.compute_metrics(x, y, student_out)

    def train_step(self, data: Tuple[tf.Tensor, tf.Tensor]) -> Dict[str, tf.Tensor]:
        """Single training step."""
        x, y = data
        with tf.GradientTape() as tape:
            student_out = self.student(x, training=True)
            losses = self._batch_losses(x, y, student_out)
        trainable_vars = self.student.trainable_variables
        grads = tape.gradient(losses[0], trainable_vars)
        self.optimizer.apply_gradients(zip(grads, trainable_vars))
        return self._track(x, y, student_out, losses)

    def test_step(self, data: Tuple[tf.Tensor, tf.Tensor]) -> Dict[str, tf.Tensor]:
        """Single test/validation step."""
        x, y = data
        student_out = self.student(x, training=False)
        return self._track(x, y, student_out, self._batch_losses(x, y, student_out))

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        """Forward pass through student (returns softmax probabilities)."""
        return self.student(inputs, training=training)
    
    def _compute_distillation_loss(
        self,
        teacher_probs: tf.Tensor,
        student_out: tf.Tensor,
        temperature,
    ) -> tf.Tensor:
        """
        Distillation loss between teacher probabilities and the student output.

        Both are softened with softmax(log(prob) / T), which equals softmax(logits / T).
        The soft loss is multiplied by T², because its gradients shrink by 1/T²
        (Hinton et al., 2015); without it alpha would mean something else at each T.

        Args:
            teacher_probs: Teacher probabilities (batch, classes), not softened.
            student_out:   Student output (batch, classes), logits or probabilities.
            temperature:   Softening temperature (>1 = softer, =1 = unchanged).
        """
        if self.mode in ("soft", "hybrid"):
            soft_loss = self._soft_loss(self._soften(teacher_probs, temperature), student_out, temperature)
            if self.mode == "soft":
                return soft_loss

        # Pseudo-labels: argmax of teacher probabilities
        hard_loss = self.student_loss_fn(tf.argmax(teacher_probs, axis=1), student_out)
        return hard_loss if self.mode == "hard" else 0.7 * soft_loss + 0.3 * hard_loss

    @staticmethod
    def _soften(probs, temperature):
        return tf.nn.softmax(tf.math.log(tf.clip_by_value(probs, 1e-7, 1.0)) / temperature)

    def _soft_loss(self, softened_teacher, student_out, temperature):
        """KL divergence to teacher targets that are already softened with `temperature`."""
        if self.student_is_logit:
            student_out = tf.nn.softmax(student_out)
        return self.distillation_loss_fn(
            softened_teacher, self._soften(student_out, temperature)) * temperature ** 2

    def _is_logit_output(self, model: tf.keras.Model) -> bool:
        """Heuristic check if a model outputs raw logits or softmax probabilities."""
        try:
            # 1. Check if it's an EnsembleTeacher (which current implementation always outputs softmax)
            # Use name check to avoid circular imports
            if "EnsembleTeacher" in str(type(model)):
                return False 
            
            # 2. Check output layer activation
            last_layer = None
            if hasattr(model, 'outputs') and len(model.outputs) > 0:
                output_tensor = model.outputs[0]
                # Keras 3 robust way
                if hasattr(output_tensor, 'node') and hasattr(output_tensor.node, 'layer'):
                    last_layer = output_tensor.node.layer
                # Keras 2 robust way
                elif hasattr(output_tensor, '_keras_history'):
                    last_layer = output_tensor._keras_history[0]
            
            # Fallback for Sequential or other models where outputs might not have history
            if last_layer is None and hasattr(model, 'layers') and len(model.layers) > 0:
                last_layer = model.layers[-1]

            if last_layer is not None:
                # Explicit check for Softmax layer (no activation attribute)
                if "Softmax" in last_layer.__class__.__name__:
                    return False
                
                # Check for activation attribute (Common for Dense/Conv layers)
                if hasattr(last_layer, 'activation'):
                    act = last_layer.activation
                    if act is None: return True
                    
                    # Handle string-based activations (e.g., 'softmax', 'linear')
                    name = act if isinstance(act, str) else getattr(act, '__name__', '').lower()
                    if name == 'linear': return True
                    if name == 'softmax': return False
                    
                    # Check for linear activation objects
                    if act == tf.keras.activations.linear: return True
        except:
            pass
        # Default to whatever the current global configuration suggests if we can't be sure
        return params.USE_LOGITS

    def get_student(self) -> tf.keras.Model:
        """Return the trained student model."""
        return self.student
    
    def get_config(self) -> Dict[str, Any]:
        """Get configuration for serialization."""
        config = super().get_config()
        config.update({
            'temperature': self.temperature,
            'alpha': self.alpha,
            'mode': self.mode,
            'use_attention_transfer': self.use_attention_transfer,
            'attention_layer_names': self.attention_layer_names,
        })
        return config


class AdaptiveEnsembleDistiller(Distiller):
    """
    Distillation from an AdaptiveEnsembleTeacher with per-teacher temperature
    scaling + stop_gradient self-distillation.

    This distiller drives the training progress signal into the
    AdaptiveEnsembleTeacher so it can compute the self-teacher weight ramp.

    All tunable values live in ``config/distillation.py``.
    """

    def __init__(
        self,
        student: tf.keras.Model,
        adaptive_teacher: AdaptiveEnsembleTeacher,
        mode: str = dist_cfg.DISTILLATION_MODE,
        alpha: float = dist_cfg.DISTILLATION_ALPHA,
        **kwargs
    ):
        # The teacher softens its own outputs (one temperature per teacher). The student
        # is softened with their base temperature: compared at 1.0, it would learn to
        # be as unsure as the softened targets.
        super().__init__(
            student=student,
            teacher=adaptive_teacher,
            temperature=float(adaptive_teacher.base_temperature),
            alpha=alpha,
            mode=mode,
            **kwargs
        )
        self.adaptive_teacher = adaptive_teacher
        # A variable, so the compiled train step reads each epoch's value
        self._progress_var = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.total_epochs = 1  # updated by caller or schedule callback

    def _apply_schedule(self):
        super()._apply_schedule()
        # The base __init__ sets current_epoch before the variable exists
        var = getattr(self, "_progress_var", None)
        if var is not None:
            var.assign(min(1.0, self._epoch / max(1, self.total_epochs - 1)))

    def set_total_epochs(self, epochs: int):
        """Set total epochs for self-teacher weight ramp calculation."""
        self.total_epochs = max(1, epochs)
        self._apply_schedule()

    def _get_progress(self) -> tf.Tensor:
        """Training progress [0, 1] for the self-teacher weight ramp."""
        return tf.convert_to_tensor(self._progress_var)

    def _teacher_targets(self, x: tf.Tensor) -> tf.Tensor:
        """Teacher probabilities, already softened with the per-teacher temperatures."""
        # `progress` ramps the weight of the self-teacher
        return self.adaptive_teacher(x, training=False, progress=self._get_progress())

    def _distillation_loss(self, x: tf.Tensor, student_out: tf.Tensor) -> tf.Tensor:
        targets = self._teacher_targets(x)
        if self.mode != "hard":
            soft_loss = self._soft_loss(targets, student_out, self._temperature_var)
            if self.mode == "soft":
                return soft_loss
        hard_loss = self.student_loss_fn(tf.argmax(targets, axis=1), student_out)
        return hard_loss if self.mode == "hard" else 0.7 * soft_loss + 0.3 * hard_loss

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.student(inputs, training=training)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            'total_epochs': self.total_epochs,
        })
        return config


class ProgressiveDistiller(Distiller):
    """
    Progressive distillation with dynamic temperature and alpha.
    Starts with high temperature (softer targets) and low alpha (more teacher guidance),
    then gradually transitions to lower temperature and higher alpha (more hard labels).
    """
    
    def __init__(
        self,
        student: tf.keras.Model,
        teacher: tf.keras.Model,
        initial_temperature: float = 8.0,
        final_temperature: float = 2.0,
        initial_alpha: float = 0.3,
        final_alpha: float = 0.8,
        total_epochs: int = 50,
        mode: str = 'soft',
        temperature: Optional[float] = None,  # Backward compat: overrides initial_temperature
        alpha: Optional[float] = None,        # Backward compat: overrides initial_alpha
        **kwargs
    ):
        """
        Initialize progressive distiller.
        
        Args:
            student: Student model to train
            teacher: Teacher model
            initial_temperature: Starting temperature
            final_temperature: Ending temperature
            initial_alpha: Starting alpha
            final_alpha: Ending alpha
            total_epochs: Total training epochs
            mode: Distillation mode
            temperature: Backward compat alias for initial_temperature
            alpha: Backward compat alias for initial_alpha
        """
        # Handle backward-compatible parameter names
        if temperature is not None:
            initial_temperature = temperature
        if alpha is not None:
            initial_alpha = alpha
        
        # Remove any conflicting kwargs that would be passed to Distiller
        kwargs.pop('temperature', None)
        kwargs.pop('alpha', None)
        
        super().__init__(
            student=student,
            teacher=teacher,
            temperature=initial_temperature,
            alpha=initial_alpha,
            mode=mode,
            **kwargs
        )
        
        self.initial_temperature = initial_temperature
        self.final_temperature = final_temperature
        self.initial_alpha = initial_alpha
        self.final_alpha = final_alpha
        self.total_epochs = total_epochs
    
    def _apply_schedule(self):
        """Update temperature and alpha based on progress."""
        if not hasattr(self, "total_epochs"):    # called by the base __init__
            return super()._apply_schedule()
        progress = min(1.0, self._epoch / max(1, self.total_epochs - 1))
        
        # Linearly decrease temperature
        self.temperature = (
            self.initial_temperature * (1 - progress) + 
            self.final_temperature * progress
        )
        
        # Linearly increase alpha (more weight on hard labels over time)
        self.alpha = (
            self.initial_alpha * (1 - progress) + 
            self.final_alpha * progress
        )
        super()._apply_schedule()

    def get_config(self) -> Dict[str, Any]:
        """Get configuration for serialization."""
        config = super().get_config()
        config.update({
            'initial_temperature': self.initial_temperature,
            'final_temperature': self.final_temperature,
            'initial_alpha': self.initial_alpha,
            'final_alpha': self.final_alpha,
            'total_epochs': self.total_epochs,
        })
        return config


class EnsembleDistiller(Distiller):
    """
    Distillation from multiple teachers.
    Combines predictions from multiple teachers for richer soft targets.
    """
    
    def __init__(
        self,
        student: tf.keras.Model,
        teachers: list,
        teacher_weights: Optional[list] = None,
        temperature: float = 4.0,
        alpha: float = 0.7,
        **kwargs
    ):
        """
        Initialize ensemble distiller.
        
        Args:
            student: Student model to train
            teachers: List of teacher models
            teacher_weights: Weights for each teacher (default: equal)
            temperature: Softening temperature
            alpha: Balance between hard labels and teacher
        """
        # Use first teacher as primary for compatibility
        super().__init__(
            student=student,
            teacher=teachers[0],
            temperature=temperature,
            alpha=alpha,
            **kwargs
        )
        
        self.teachers = teachers
        self.num_teachers = len(teachers)
        
        # Set teacher weights
        if teacher_weights is None:
            self.teacher_weights = [1.0 / self.num_teachers] * self.num_teachers
        else:
            self.teacher_weights = teacher_weights
        
        # Freeze all teachers
        for teacher in self.teachers:
            teacher.trainable = False
    
    def _teacher_targets(self, x: tf.Tensor) -> tf.Tensor:
        """Weighted average of the teachers' probabilities."""
        return tf.add_n([
            weight * _extract_teacher_probs(teacher, teacher(x, training=False))
            for teacher, weight in zip(self.teachers, self.teacher_weights)
        ])


class MixedInputDistiller(Distiller):
    """
    Distiller that handles different input shapes for teacher and student.
    Commonly used when distilling an RGB teacher into a Grayscale student.
    """

    def __init__(
        self,
        student: tf.keras.Model,
        teacher: tf.keras.Model,
        teacher_input_fn: Optional[Callable] = None,
        **kwargs
    ):
        """
        Initialize the mixed-input distiller.

        Args:
            student:          Student model (e.g. grayscale)
            teacher:          Teacher model (e.g. RGB)
            teacher_input_fn: Function to convert student input to teacher input
                             (e.g., lambda x: tf.image.grayscale_to_rgb(x))
        """
        super().__init__(student, teacher, **kwargs)
        self.teacher_input_fn = teacher_input_fn

    def _teacher_targets(self, x: tf.Tensor) -> tf.Tensor:
        """Teacher probabilities, from inputs converted to what the teacher expects."""
        return super()._teacher_targets(self.teacher_input_fn(x) if self.teacher_input_fn else x)

    def get_config(self) -> Dict[str, Any]:
        """Get configuration for serialization."""
        config = super().get_config()
        # Note: teacher_input_fn is generally not serializable if it's a lambda
        return config