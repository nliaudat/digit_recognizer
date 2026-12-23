# utils/train_callbacks.py
"""
Centralized callback creation for training.
Handles: early stopping, model checkpointing, LR scheduling, CSV logging, etc.
"""

import os
from contextlib import contextmanager, nullcontext

import numpy as np
import tensorflow as tf

import config as params
from utils.augmentation import create_augmentation_safety_monitor
from utils.train_checkpoint import TFLiteCheckpoint, save_training_state, load_training_state
from utils.train_helpers import (
    DynamicLRProxy, 
    LRWarmupCallback, 
    IntelligentFocalLossController, 
    DynamicSchedulerController, 
    PerClassAccuracyCallback
)
from utils.train_progressbar import TQDMProgressBar


class EMAWeights(tf.keras.callbacks.SwapEMAWeights):
    """Validate, checkpoint and restore the averaged weights instead of the raw ones.

    Must be the first callback, so that all others see the averaged weights in
    on_epoch_end. Does nothing if the optimizer was built without use_ema.
    """

    def __init__(self):
        super().__init__(swap_on_epoch=True)
        self._swapped_optimizer = None

    def _uses_ema(self):
        optimizer = self.model.optimizer
        optimizer = getattr(optimizer, 'inner_optimizer', optimizer)   # LossScaleOptimizer
        return getattr(optimizer, 'use_ema', False)

    def _swap_variables(self):
        if self._uses_ema():
            super()._swap_variables()
            self._swapped_optimizer = self.model.optimizer

    def _finalize_ema_values(self):
        if self._uses_ema():
            super()._finalize_ema_values()

    def on_epoch_begin(self, epoch, logs=None):
        if self._ema_weights_in_model and self.model.optimizer is not self._swapped_optimizer:
            self._ema_weights_in_model = False   # optimizer replaced: nothing to swap back
        super().on_epoch_begin(epoch, logs)

    @contextmanager
    def raw_weights(self):
        """Put the raw weights back in the model, and the averages in the optimizer."""
        swap = self._ema_weights_in_model and self.model.optimizer is self._swapped_optimizer
        if swap:
            self._swap_variables()
        try:
            yield
        finally:
            if swap:
                self._swap_variables()


class StateCheckpointCallback(tf.keras.callbacks.Callback):
    """
    Periodically saves the full training state (optimizer weights + controller
    callback states) so that ``--resume`` can restore everything perfectly.
    
    Saves to ``<training_dir>/training_state.json`` + ``<training_dir>/training_state_optimizer.npy``
    every ``checkpoint_freq`` epochs.
    """

    def __init__(self, training_dir, callbacks, checkpoint_freq=5):
        super().__init__()
        self.training_dir = training_dir
        self.callbacks = callbacks
        self.checkpoint_freq = checkpoint_freq

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.checkpoint_freq != 0:
            return
        # Defensive guard: self.callbacks should be a list, but protect against None
        if not self.callbacks:
            return
        # Collect controller callbacks that have get_state() — may be empty,
        # but we still call save_training_state so optimizer weights are saved.
        controllers = [cb for cb in self.callbacks if hasattr(cb, 'get_state')]
        state_path = os.path.join(self.training_dir, "training_state.json")
        ema = next((cb for cb in self.callbacks if isinstance(cb, EMAWeights)), None)
        with ema.raw_weights() if ema else nullcontext():
            save_training_state(state_path, controllers, self.model)


class PhaseLogger(tf.keras.callbacks.Callback):
    """Adds the loss and learning-rate phase that the epoch was trained with to its logs.

    focal_gamma  gamma of the loss (0 = plain cross-entropy)
    loss_phase   number of FOCAL_GAMMA_VALUES switched on so far
    lr_phase     index in LR_SCHEDULER_SEQUENCE

    Must run before the controllers, which change these values at the end of an epoch.
    """
    COLUMNS = ("focal_gamma", "loss_phase", "lr_phase")

    def __init__(self, callbacks):
        super().__init__()
        self.callbacks = callbacks     # the live list: controllers are added to it later

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        focal = next((c for c in self.callbacks if hasattr(c, "current_gamma")), None)
        schedule = next((c for c in self.callbacks if hasattr(c, "current_phase")), None)

        loss = getattr(self.model, "loss", None)
        if isinstance(loss, dict):
            loss = next(iter(loss.values()), None)
        gamma = getattr(loss, "gamma", None)
        if gamma is None:
            gamma = focal.current_gamma if focal else 0.0
        logs["focal_gamma"] = float(gamma)

        reached = 0.0
        if focal:
            ramping = getattr(focal, "_ramp_start_epoch", -1) >= 0
            reached = focal._ramp_target_gamma if ramping else focal.current_gamma
        logs["loss_phase"] = float(sum(reached >= g - 1e-6 for g in focal.gammas)) if focal else 0.0
        logs["lr_phase"] = float(schedule.current_phase) if schedule else 0.0


def create_callbacks(output_dir, tflite_manager, representative_data, total_epochs, monitor, debug=False, validation_data=None, x_train_raw=None):
    """Create comprehensive training callbacks with robust error handling"""
    
    callbacks = []
    
    # Early stopping
    if params.USE_EARLY_STOPPING:
        mode = 'max' if 'accuracy' in params.EARLY_STOPPING_MONITOR else 'min'
            
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=params.EARLY_STOPPING_MONITOR,
                patience=params.EARLY_STOPPING_PATIENCE,
                min_delta=params.EARLY_STOPPING_MIN_DELTA,
                restore_best_weights=params.RESTORE_BEST_WEIGHTS,
                mode=mode,
                verbose=1 if debug else 0
            )
        )
    
    # Augmentation Safety Monitor
    if params.USE_DATA_AUGMENTATION and validation_data is not None:
        safety_monitor = create_augmentation_safety_monitor(
            validation_data=validation_data,
            debug=debug
        )
        callbacks.append(safety_monitor)
        if debug:
            print("🔒 AugmentationSafetyMonitor callback added")
    
    # Best model checkpoint
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, "best_model.keras"),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1 if debug else 0,
            save_weights_only=False,
            save_freq='epoch'
        )
    )

    # TFLite model checkpoint - pass x_train_raw if available
    callbacks.append(
        TFLiteCheckpoint(tflite_manager, representative_data, x_train_raw, save_frequency=params.CHECKPOINT_FREQUENCY)
    )

    
    # Learning rate scheduler — respects LR_SCHEDULER_TYPE from parameters.py
    scheduler_type = getattr(params, 'LR_SCHEDULER_TYPE', 'reduce_on_plateau')
    use_dynamic_scheduler = getattr(params, 'USE_DYNAMIC_SCHEDULER', False)

    if use_dynamic_scheduler:
        # Dynamic mode: a proxy object holds the current schedule function.
        # DynamicSchedulerController swaps it at runtime when thresholds are crossed.
        lr_proxy = DynamicLRProxy()
        # Phase-0 scheduler is activated in DynamicSchedulerController.on_train_begin;
        # register the proxy as a LearningRateScheduler now so Keras picks it up.
        callbacks.append(
            tf.keras.callbacks.LearningRateScheduler(lr_proxy, verbose=0)
        )
        # Also keep ReduceLROnPlateau if the sequence contains it, so it still operates
        # as an additional layer of decay within the reduce_on_plateau phases.
        if 'reduce_on_plateau' in getattr(params, 'LR_SCHEDULER_SEQUENCE', []):
            callbacks.append(
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor=params.LR_SCHEDULER_MONITOR,
                    factor=params.LR_SCHEDULER_FACTOR,
                    patience=params.LR_SCHEDULER_PATIENCE,
                    min_lr=params.LR_SCHEDULER_MIN_LR,
                    verbose=1 if debug else 0,
                )
            )
        if debug:
            print(f"🔀 DynamicSchedulerController mode (proxy registered, LR phases: "
                  f"{getattr(params, 'LR_SCHEDULER_SEQUENCE', [])})")

    elif scheduler_type == 'onecycle':
        # OneCycleLR: warm up to peak LR over ONECYCLE_WARMUP_FRACTION of epochs,
        # then cosine-decay to near-zero over the remaining epochs.
        warmup_frac = getattr(params, 'ONECYCLE_WARMUP_FRACTION', 0.3)
        warmup_steps = max(1, int(total_epochs * warmup_frac))
        decay_steps  = max(1, total_epochs - warmup_steps)
        min_lr = getattr(params, 'COSINE_DECAY_ALPHA', 1e-6)
        peak_lr = params.LEARNING_RATE
        initial_lr_frac = getattr(params, 'ONECYCLE_INITIAL_LR_FRACTION', 0.1)
        warmup_schedule = tf.keras.optimizers.schedules.PolynomialDecay(
            initial_learning_rate=peak_lr * initial_lr_frac, decay_steps=warmup_steps,
            end_learning_rate=peak_lr, power=1.0,
        )
        cosine_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=peak_lr, decay_steps=decay_steps, alpha=min_lr / peak_lr,
        )
        def _onecycle_lr(epoch):
            return float(warmup_schedule(epoch) if epoch < warmup_steps
                         else cosine_schedule(epoch - warmup_steps))
        callbacks.append(tf.keras.callbacks.LearningRateScheduler(_onecycle_lr, verbose=0))
        if debug:
            print(f"🔁 OneCycleLR scheduler added (warmup={warmup_steps} epochs → "
                  f"peak {peak_lr:.2e}, then cosine → {min_lr:.0e})")

    elif scheduler_type == 'cosine':
        # CosineDecayRestarts: cyclic warm restarts to escape local minima.
        first_decay_steps = max(1, getattr(params, 'LR_WARMUP_EPOCHS', 10))
        lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
            initial_learning_rate=params.LEARNING_RATE,
            first_decay_steps=first_decay_steps,
            t_mul=2.0, m_mul=0.9,
            alpha=getattr(params, 'COSINE_DECAY_ALPHA', 1e-6),
        )
        callbacks.append(
            tf.keras.callbacks.LearningRateScheduler(
                lambda epoch: float(lr_schedule(epoch)), verbose=0,
            )
        )
        if debug:
            print(f"🌀 CosineDecayRestarts LR scheduler added "
                  f"(first_decay={first_decay_steps} epochs)")

    elif scheduler_type == 'exponential':
        callbacks.append(
            tf.keras.callbacks.LearningRateScheduler(
                lambda epoch: params.LEARNING_RATE * (params.EXPONENTIAL_DECAY_RATE ** (epoch // params.EXPONENTIAL_DECAY_STEPS)),
                verbose=0,
            )
        )
        if debug:
            print("📉 Exponential decay LR scheduler added")

    elif scheduler_type == 'step':
        callbacks.append(
            tf.keras.callbacks.LearningRateScheduler(
                lambda epoch: params.LEARNING_RATE * (params.STEP_DECAY_GAMMA ** (epoch // params.STEP_DECAY_STEP_SIZE)),
                verbose=0,
            )
        )
        if debug:
            print("📉 Step decay LR scheduler added")

    else:  # 'reduce_on_plateau' (default / fallback)
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=params.LR_SCHEDULER_MONITOR,
                factor=params.LR_SCHEDULER_FACTOR,
                patience=params.LR_SCHEDULER_PATIENCE,
                min_lr=params.LR_SCHEDULER_MIN_LR,
                verbose=1 if debug else 0,
            )
        )
        if debug:
            print("📉 ReduceLROnPlateau LR scheduler added")

    # LR Warm-up — ramps LR from a small fraction up to LEARNING_RATE over
    # LR_WARMUP_EPOCHS epochs; deactivates itself once warm-up is done.
    # Must come AFTER ReduceLROnPlateau in the list so that on_epoch_begin
    # (warm-up) and on_epoch_end (plateau scheduler) don't interfere.
    if getattr(params, 'USE_LR_WARMUP', False):
        callbacks.append(
            LRWarmupCallback(
                initial_lr=params.LEARNING_RATE,
                warmup_epochs=getattr(params, 'LR_WARMUP_EPOCHS', 5),
                initial_scale=getattr(params, 'LR_WARMUP_INITIAL_SCALE', 0.1),
            )
        )
        if debug:
            print("🌡️  LRWarmupCallback callback added")
    
    # TQDM progress bar
    callbacks.append(
        TQDMProgressBar(total_epochs, monitor, debug)
    )
    
    # CSV Logger with robust error handling
    csv_path = os.path.join(output_dir, 'training_log.csv')
    os.makedirs(output_dir, exist_ok=True)
    
    # Test directory writability
    try:
        test_file = os.path.join(output_dir, 'test_write.tmp')
        with open(test_file, 'w') as f:
            f.write('test')
        os.remove(test_file)
        if debug:
            print("✅ Output directory is writable")
    except Exception as e:
        print(f"❌ Output directory not writable: {e}")
        csv_path = 'training_log_fallback.csv'
        if debug:
            print(f"🔄 Using fallback path: {csv_path}")
    
    callbacks.append(PhaseLogger(callbacks))   # before CSVLogger, which writes what it adds

    csv_logger = tf.keras.callbacks.CSVLogger(
        filename=csv_path,
        separator=',',
        append=bool(getattr(params, 'RESUME_MODEL_PATH', ''))
    )
    callbacks.append(csv_logger)
    
    # Intelligent Focal Loss Controller
    is_focal = params.LOSS_TYPE in ["focal_loss", "IntelligentFocalLossController"]
    if is_focal and getattr(params, 'MODEL_ARCHITECTURE', '') != "original_haverland":
        callbacks.append(
            IntelligentFocalLossController(
                accuracy_thresholds=params.FOCAL_ACCURACY_THRESHOLDS,
                gamma_values=params.FOCAL_GAMMA_VALUES,
                alpha=params.FOCAL_ALPHA,
                plateau_patience=params.FOCAL_PLATEAU_PATIENCE,
                plateau_min_delta=params.FOCAL_PLATEAU_MIN_DELTA,
                val_ds=validation_data,
                debug=debug
            )
        )
        if debug:
            print("🎯 IntelligentFocalLossController callback added")

    # Dynamic Scheduler Controller — must come AFTER FocalLoss controller so
    # both can read val_accuracy from the same logs dict in on_epoch_end.
    if use_dynamic_scheduler:
        callbacks.append(
            DynamicSchedulerController(lr_proxy=lr_proxy, debug=debug)
        )
        if debug:
            print("🔀 DynamicSchedulerController callback added")

    # Per-Class Accuracy Callback
    if validation_data is not None:
        callbacks.append(
            PerClassAccuracyCallback(
                val_ds=validation_data,
                every_n_epochs=5,
                debug=debug
            )
        )
        if debug:
            print("📊 PerClassAccuracyCallback callback added")

    # Training state checkpoint — saves optimizer weights + controller states
    # every CHECKPOINT_FREQUENCY epochs for perfect resume support.
    # Must come AFTER all controller callbacks so they're in the list.
    callbacks.append(
        StateCheckpointCallback(
            training_dir=output_dir,
            callbacks=callbacks,
            checkpoint_freq=params.CHECKPOINT_FREQUENCY,
        )
    )
    if debug:
        print("💾 StateCheckpointCallback added (optimizer + controllers)")

    # TensorBoard Logger
    tb_log_dir = os.path.join(output_dir, 'tensorboard_logs')
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=tb_log_dir,
        histogram_freq=1 if debug else 0,
        update_freq='epoch'
    )
    callbacks.append(tensorboard_callback)
    
    # Create checkpoints directory
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
    
    if debug:
        print("🔍 Callbacks created:")
        for i, callback in enumerate(callbacks):
            print(f"   {i+1}. {callback.__class__.__name__}")
    
    # ── Multi-head Combined Accuracy Callback ─────────────────────────────
    # For v41 (multi-head models), inject combined tens*10+units accuracy
    # into val_accuracy before early stopping / checkpointing run.
    # Must be added early (at the top) so val_accuracy is available to them.
    # Must be added to callbacks list immediately — we prepend at the end.
    _multihead_cb = None
    is_multihead = params.MODEL_ARCHITECTURE in getattr(params, 'MULTI_HEAD_MODELS', [])
    if is_multihead and validation_data is not None:
        from models import combine_multiheads
        class CombinedAccuracyCallback(tf.keras.callbacks.Callback):
            """Injects combined head accuracy into val_accuracy."""
            def __init__(self, val_data):
                super().__init__()
                self.val_data = val_data
            def on_epoch_end(self, epoch, logs=None):
                if logs is None:
                    return
                # Skip multi-head logic for single-head fallback (NB_CLASSES <= 10)
                if len(self.model.outputs) <= 1:
                    return
                correct = 0
                total = 0
                # val_data is (x_val, y_val) arrays — predict on the whole set at once
                x_val, y_val = self.val_data
                preds = self.model.predict(x_val, verbose=0, batch_size=params.BATCH_SIZE)
                joint = combine_multiheads(preds, model=self.model)
                if isinstance(joint, tf.Tensor):
                    joint = joint.numpy()
                pred_cls = np.argmax(joint, axis=-1)
                # Recombine dict labels to scalar 0-99
                if isinstance(y_val, dict):
                    # v41: tens_probs / units_probs ;  v42: integer_probs / decimal_probs
                    if 'tens_probs' in y_val:
                        y_true = np.squeeze(y_val['tens_probs']) * 10 + np.squeeze(y_val['units_probs'])
                        y_true_int = np.squeeze(y_val['tens_probs'])
                        y_true_dec = np.squeeze(y_val['units_probs'])
                    else:
                        y_true = np.squeeze(y_val['integer_probs']) * 10 + np.squeeze(y_val['decimal_probs'])
                        y_true_int = np.squeeze(y_val['integer_probs'])
                        y_true_dec = np.squeeze(y_val['decimal_probs'])
                else:
                    y_true = np.squeeze(y_val)
                    y_true_int = y_true // 10
                    y_true_dec = y_true % 10
                logs['val_accuracy'] = float(np.mean(pred_cls == y_true))
                # Per-head accuracy for CSV logging
                pred_int = np.argmax(preds[0], axis=-1)
                pred_dec = np.argmax(preds[1], axis=-1)
                logs['val_integer_acc'] = float(np.mean(pred_int == np.squeeze(y_true_int)))
                logs['val_decimal_acc'] = float(np.mean(pred_dec == np.squeeze(y_true_dec)))

        _multihead_cb = CombinedAccuracyCallback(validation_data)
        callbacks.insert(0, _multihead_cb)
        if debug:
            print("🎯 CombinedAccuracyCallback prepended (multi-head val_accuracy)")

    if getattr(params, 'USE_EMA', False):
        callbacks.insert(0, EMAWeights())

    return callbacks
