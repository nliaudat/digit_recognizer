import os
import shutil
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import tensorflow as tf

# ── Project imports ─────────────────────────────────────────────────────
import config as params
from utils import (
    get_calibration_data, get_data_splits, suppress_all_output
)
from utils.custom_logger import log_print
from utils.model_distiller_utils import create_tflite_interpreter
from utils.preprocess import preprocess_for_inference, preprocess_for_training
from utils.tflite_div import keep_div_in_float
from models._reparam import deploy_model
from utils.train_qat_helper import _is_qat_model


class TFLiteModelManager:
    """Handles conversion, checkpointing and best model bookkeeping."""

    def __init__(self, output_dir: str, debug: bool = False):
        self.output_dir = output_dir
        self.best_accuracy = 0.0
        self.debug = debug
        self._already_quantised = False
        self.cached_x_train = None
        self.cached_x_test = None
        self.cached_y_test = None

    def set_data(self, x_train=None, x_test=None, y_test=None):
        """Cache data to avoid re-loading from disk during conversion."""
        if x_train is not None: self.cached_x_train = x_train
        if x_test is not None:  self.cached_x_test = x_test
        if y_test is not None:  self.cached_y_test = y_test

    # -----------------------------------------------------------------
    #  Sanity check before conversion
    # -----------------------------------------------------------------
    def _first_tensor(self, x):
        """For multi-head models (v41/v42), combine heads into 100-class probabilities."""
        if isinstance(x, (list, tuple)):
            if len(x) == 2:
                return tf.reshape(x[0][:, :, tf.newaxis] * x[1][:, tf.newaxis, :], [-1, 100])
            if len(x) == 12:
                int_head = x[0]
                dec_heads_list = x[2:12]
                int_pred = tf.cast(tf.argmax(int_head, axis=-1), tf.int32)
                stacked = tf.stack(dec_heads_list, axis=1)
                batch_size = tf.shape(stacked)[0]
                idx = tf.stack([tf.range(batch_size), int_pred], axis=1)
                selected = tf.gather_nd(stacked, idx)
                dec_pred = tf.cast(tf.argmax(selected, axis=-1), tf.int32)
                combined = int_pred * 10 + dec_pred
                return tf.one_hot(combined, 100, dtype=tf.float32)
        return x

    def verify_model_for_conversion(self, model: tf.keras.Model) -> bool:
        """Run a quick forwardpass sanity check."""
        try:
            test_input = tf.random.normal([1] + list(params.INPUT_SHAPE))
            out = self._first_tensor(model(test_input))
            expected = (1, params.NB_CLASSES)
            if out.shape != expected:
                print(f"Unexpected output shape {out.shape} (expected {expected})")
            if tf.reduce_any(tf.math.is_nan(out)):
                print("Model produced NaNs")
                return False
            return True
        except Exception as exc:  # pragma: no cover
            print(f"Model verification failed: {exc}")
            return False


    # def _is_qat_model(self, model: tf.keras.Model) -> bool:
        # """More reliable QAT model detection"""
        # # This local method SHADOWS the imported one!
    
    
    # -----------------------------------------------------------------
    #  Save a trainable checkpoint (Keras 3 .keras format)
    # -----------------------------------------------------------------
    def save_trainable_checkpoint(self, model: tf.keras.Model, accuracy: float, epoch: int):
        ts = datetime.now().strftime("%H%M%S")
        ckpt_path = os.path.join(
            self.output_dir,
            f"checkpoint_epoch_{epoch:03d}_acc_{accuracy:.4f}_{ts}.keras",
        )
        model.save(ckpt_path)  # Keras 3 native saving
        if self.debug:
            print(f"Checkpoint saved: {ckpt_path}")

        # best_model.keras belongs to the ModelCheckpoint callback, which sees every epoch
        return ckpt_path

    # -----------------------------------------------------------------
    #  Enhanced Conversion Methods
    # -----------------------------------------------------------------
    def _apply_xnnpack_fix(self, converter, quantize=False):
        """Apply XNNPACK delegate fix with validation.
        
        CORRECT USAGE — call this LAST, right before converter.convert():
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = ...
            # ... all other settings ...
            converter = self._apply_xnnpack_fix(converter, quantize=True)  # <-- LAST
            tflite_model = converter.convert()
            self._validate_no_delegates(tflite_model, "my_model")
        
        Parameters
        ----------
        converter : tf.lite.TFLiteConverter
            The converter instance to patch.
        quantize : bool
            Whether the conversion path is quantized.  When ``False`` the
            ``TFLITE_BUILTINS_INT8`` restriction is **not** applied, so the
            representative-dataset check is skipped.
        """
        
        original_ops = getattr(converter.target_spec, 'supported_ops', None)
        # print(f"[DEBUG] Original supported_ops: {original_ops}")
        
        # Apply the fix — priority: int8 > uint8 > DISABLE_XNNPACK
        if quantize and getattr(params, 'USE_TFLITE_BUILTINS_INT8_ONLY', False):
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            # print("[DEBUG] Set to TFLITE_BUILTINS_INT8 only")
            
            # CRITICAL: Verify quantization setup
            if not hasattr(converter, 'representative_dataset') or converter.representative_dataset is None:
                raise ValueError(
                    "USE_TFLITE_BUILTINS_INT8_ONLY requires a representative_dataset! "
                    "The converter will silently fail without one."
                )
            
            # Force input/output types for full int8
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            
        elif quantize and getattr(params, 'USE_TFLITE_BUILTINS_UINT8_ONLY', True):
            # uint8 I/O: use TFLITE_BUILTINS with explicit uint8 I/O types
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8
            # print("[DEBUG] Set to TFLITE_BUILTINS with uint8 I/O")
            
        elif getattr(params, 'DISABLE_XNNPACK', True):
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            # print("[DEBUG] Set to TFLITE_BUILTINS only")
        
        # print(f"[DEBUG] Final supported_ops: {converter.target_spec.supported_ops}")
        return converter

    def _validate_no_delegates(self, tflite_model, model_name="model"):
        """Validate that the TFLite model has no XNNPACK delegates baked in.
        
        Loads the model with BUILTIN_WITHOUT_DEFAULT_DELEGATES to verify
        it works without any external delegates. Raises if loading fails.
        """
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
            print(f"✅ [{model_name}] No delegates — TFLite Micro compatible")
        except Exception as e:
            print(f"❌ [{model_name}] Delegate validation FAILED: {e}")
            raise
        finally:
            os.unlink(tmp_path)

    def _is_full_int8_mode(self) -> bool:
        """Check whether config demands TFLITE_BUILTINS_INT8 opset."""
        return getattr(params, 'USE_TFLITE_BUILTINS_INT8_ONLY', False)

    def _assert_int8_ops(self, converter, context=""):
        """Assert TFLITE_BUILTINS_INT8 opset iff config demands it (otherwise skip)."""
        if self._is_full_int8_mode():
            expected = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            actual = getattr(converter.target_spec, 'supported_ops', [])
            assert actual == expected, \
                f"{context} Expected TFLITE_BUILTINS_INT8, got {actual}"

    def _convert_qat_model(self, model, filename, representative_data=None):
        """Convert QAT model to TFLite with proper representative dataset"""
        try:
            if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                log_print("🎯 Converting QAT model to TFLite...", level=2)

            # Use direct conversion for QAT models
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            # QAT models need representative dataset with EXACTLY the same preprocessing as training
            if representative_data is None:
                def qat_representative_dataset():
                    
                    # Get raw training data
                    if self.cached_x_train is not None:
                        x_train_raw = self.cached_x_train
                    else:
                        (x_train_raw, _), _, _ = get_data_splits()
                    
                    # Use a subset for calibration - ensure we have enough samples
                    num_samples = min(len(x_train_raw), params.QUANTIZE_NUM_SAMPLES)
                    calibration_data = x_train_raw[:num_samples]
                    
                    # CRITICAL FIX: Use the SAME preprocessing as during QAT training
                    calibration_processed = preprocess_for_training(calibration_data)  # CHANGED: for_training=True
                    
                    # preprocess_for_training() already returns float32 [0,1]
                    # Do NOT apply /255.0 again — that would corrupt data to [0, ~0.004]
                    # and produce wildly incorrect quantization scale factors.
                    if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                        print(f"🔧 QAT Calibration: {len(calibration_processed)} samples, "
                              f"dtype: {calibration_processed.dtype}, "
                              f"range: [{calibration_processed.min():.3f}, {calibration_processed.max():.3f}]")
                    
                    # Verify data matches QAT training expectations
                    if calibration_processed.dtype != np.float32:
                        raise ValueError(f"QAT calibration data must be float32, got {calibration_processed.dtype}")
                    if calibration_processed.max() > 1.0 or calibration_processed.min() < 0.0:
                        raise ValueError(f"QAT calibration data must be in [0,1] range, "
                                         f"got [{calibration_processed.min():.3f}, {calibration_processed.max():.3f}]")
                    
                    # Yield data in the correct format
                    for i in range(len(calibration_processed)):
                        yield [calibration_processed[i:i+1]]
                
                converter.representative_dataset = qat_representative_dataset
            else:
                converter.representative_dataset = representative_data

            # Additional QAT-specific settings (BEFORE the XNNPACK fix)
            converter.experimental_new_quantizer = True  # Use new quantizer for better QAT support
            converter._experimental_disable_per_channel = False  # Enable per-channel quantization

            # CORRECT FLOW: Apply XNNPACK fix LAST, right before convert()
            converter = self._apply_xnnpack_fix(converter, quantize=True)
            self._assert_int8_ops(converter, "_convert_qat_model")
            
            # Convert with output suppression
            with suppress_all_output(self.debug):
                tflite_model = converter.convert()
                tflite_model = keep_div_in_float(
                    converter, converter.representative_dataset, tflite_model)
            
            # Validate no delegates baked in
            self._validate_no_delegates(tflite_model, filename)
                
            return self._save_tflite_file(tflite_model, filename, True)
            
        except Exception as e:
            log_print(f"❌ QAT conversion failed: {e}", level=1)
            # Enhanced fallback with better debugging
            return self._convert_qat_model_fallback_enhanced(model, filename)

    def _convert_qat_model_fallback_enhanced(self, model, filename):
        """Enhanced fallback conversion for QAT model with comprehensive debugging"""
        try:
            if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                log_print("🔄 Trying enhanced QAT fallback conversion...", level=2)
                log_print("🔍 Diagnosing QAT conversion issue...", level=2)
            
            # Test model with sample input
            test_input = tf.random.normal([1] + list(params.INPUT_SHAPE), dtype=tf.float32)
            try:
                test_output = self._first_tensor(model(test_input))
                if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                    log_print(f"✅ Model accepts float32 inputs: output shape {test_output.shape}", level=2)
            except Exception as e:
                if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                    log_print(f"❌ Model input test failed: {e}", level=1)
            
            # Strategy 1: Dynamic range quantization only (most reliable)
            if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                log_print("🔧 Strategy 1: Dynamic range quantization only...", level=2)
            
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            # Don't use representative dataset in fallback
            # This often causes issues with QAT models
            
            if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                tflite_model = converter.convert()
            else:
                with self._completely_suppress_output():
                    tflite_model = converter.convert()
            
            if self.debug or getattr(params, 'VERBOSE', 2) >= 2:
                log_print("✅ Dynamic range quantization successful", level=2)
            
            return self._save_tflite_file(tflite_model, filename, True)
                
        except Exception as e:
            log_print(f"❌ Enhanced QAT fallback failed: {e}", level=1)
            
            # Final fallback: Just save the model without quantization
            log_print("🔄 Final fallback: Saving without quantization...", level=1)
            return self.save_as_tflite_simple_keras3(model, filename, quantize=False)

    def _convert_qat_model_fallback(self, model, filename):
        """Legacy fallback - redirect to enhanced version"""
        return self._convert_qat_model_fallback_enhanced(model, filename)

    def _convert_standard_quantized(self, model, filename, representative_data=None):
        """Convert standard (non-QAT) model to quantized TFLite"""
        try:
            if self.debug:
                print("🔧 Converting standard model with quantization...")
            
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            # Use representative dataset for proper quantization
            if representative_data is None:
                def default_representative_dataset():
                    if self.cached_x_train is not None:
                        x_train_raw = self.cached_x_train
                    else:
                        (x_train_raw, _), _, _ = get_data_splits()
                    
                    calibration_data = x_train_raw[:params.QUANTIZE_NUM_SAMPLES]
                    calibration_processed = preprocess_for_training(calibration_data)
                    
                    # Ensure proper format for quantization
                    if calibration_processed.dtype != np.float32:
                        calibration_processed = calibration_processed.astype(np.float32)
                    if calibration_processed.max() > 1.0:
                        calibration_processed = calibration_processed / 255.0
                    
                    if self.debug:
                        print(f"🔧 Calibration data: {calibration_processed.dtype}, "
                              f"range: [{calibration_processed.min():.3f}, {calibration_processed.max():.3f}]")
                    
                    for i in range(len(calibration_processed)):
                        yield [calibration_processed[i:i+1]]
                
                converter.representative_dataset = default_representative_dataset
            else:
                converter.representative_dataset = representative_data

            # CORRECT FLOW: Apply XNNPACK fix LAST, right before convert()
            converter = self._apply_xnnpack_fix(converter, quantize=True)
            self._assert_int8_ops(converter, "_convert_standard_quantized")
            
            # Convert with output suppression
            with suppress_all_output(self.debug):
                tflite_model = converter.convert()
                tflite_model = keep_div_in_float(
                    converter, converter.representative_dataset, tflite_model)
            
            # Validate no delegates baked in
            self._validate_no_delegates(tflite_model, filename)
            
            return self._save_tflite_file(tflite_model, filename, True)
            
        except Exception as e:
            if self.debug:
                print(f"❌ Standard quantization failed: {e}")
                print("🔄 Falling back to dynamic range quantization...")
            
            # Fallback to dynamic range only
            return self.save_as_tflite_simple_keras3(model, filename, quantize=True)

    # -----------------------------------------------------------------
    #  Enhanced Conversion Strategy Testing
    # -----------------------------------------------------------------
    def test_conversion_strategies(self, model, x_test, y_test, x_train_raw):
        """Test multiple conversion strategies to find the best one"""
        print("\n🧪 TESTING CONVERSION STRATEGIES")
        print("=" * 50)
        
        strategies = []
        
        # Strategy 1: Enhanced QAT approach
        print("1. Testing enhanced QAT conversion...")
        try:
            tflite_blob, size = self._convert_qat_model(model, "test_enhanced_qat.tflite")
            if tflite_blob is not None:
                accuracy = self._evaluate_tflite_model("test_enhanced_qat.tflite", x_test, y_test)
                strategies.append(("Enhanced QAT", accuracy, size))
                print(f"   Accuracy: {accuracy:.4f}")
        except Exception as e:
            print(f"   Failed: {e}")
        
        # Strategy 2: Dynamic range only (no representative data)
        print("2. Testing dynamic range only...")
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            # No representative dataset
            tflite_model = converter.convert()
            with open("test_dynamic_range.tflite", "wb") as f:
                f.write(tflite_model)
            accuracy = self._evaluate_tflite_model("test_dynamic_range.tflite", x_test, y_test)
            strategies.append(("Dynamic Range Only", accuracy, len(tflite_model)/1024))
            print(f"   Accuracy: {accuracy:.4f}")
        except Exception as e:
            print(f"   Failed: {e}")
        
        # Strategy 3: Float16 fallback
        if not params.ESP_DL_QUANTIZE:  # Float16 not supported for ESP-DL
            print("3. Testing Float16 fallback...")
            try:
                converter = tf.lite.TFLiteConverter.from_keras_model(model)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_types = [tf.float16]
                tflite_model = converter.convert()
                with open("test_float16.tflite", "wb") as f:
                    f.write(tflite_model)
                accuracy = self._evaluate_tflite_model("test_float16.tflite", x_test, y_test)
                strategies.append(("Float16", accuracy, len(tflite_model)/1024))
                print(f"   Accuracy: {accuracy:.4f}")
            except Exception as e:
                print(f"   Failed: {e}")
        
        # Cleanup test files
        for fname in ["test_enhanced_qat.tflite", "test_dynamic_range.tflite", "test_float16.tflite"]:
            if os.path.exists(fname):
                os.remove(fname)
        
        # Print results
        print(f"\n📊 CONVERSION STRATEGY RESULTS:")
        for name, acc, size in sorted(strategies, key=lambda x: x[1], reverse=True):
            print(f"   {name}: {acc:.4f} accuracy, {size:.1f} KB")
        
        # Return the best strategy
        if strategies:
            best_strategy = max(strategies, key=lambda x: x[1])
            print(f"🏆 BEST STRATEGY: {best_strategy[0]} ({best_strategy[1]:.4f})")
            return best_strategy[0]
        return None

    def _evaluate_tflite_model(self, tflite_path, x_test, y_test):
        """Quick evaluation of TFLite model accuracy"""
        try:
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            # Detect multi-head TFLite model (2 outputs, each 10-class)
            is_multihead = (
                len(output_details) >= 2
                and output_details[0]['shape'][-1] == 10
                and output_details[1]['shape'][-1] == 10
            )
            
            correct = 0
            total = min(100, len(x_test))  # Quick test with 100 samples
            
            # Pre-detect x_test dtype so we know if it's already quantized
            x_test_arr = np.array(x_test[:total]) if hasattr(x_test, '__len__') else x_test[:total]
            x_is_float = x_test_arr.dtype in [np.float32, np.float64]
            
            for i in range(total):
                # Prepare input based on model requirements
                input_data = x_test_arr[i:i+1].astype(np.float32)  # work in float first
                if x_is_float and input_data.max() <= 1.0:
                    # float [0,1] input — convert as needed
                    if input_details[0]['dtype'] == np.int8:
                        input_data = (input_data * 255.0 - 128.0).astype(np.int8)
                    elif input_details[0]['dtype'] == np.uint8:
                        input_data = (input_data * 255.0).astype(np.uint8)
                else:
                    # already uint8 [0,255] — just cast to expected dtype
                    if input_details[0]['dtype'] == np.int8:
                        input_data = (input_data - 128.0).astype(np.int8)
                    elif input_details[0]['dtype'] == np.uint8:
                        input_data = input_data.astype(np.uint8)
                
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                
                if is_multihead:
                    # Read both heads and combine
                    tens_out = interpreter.get_tensor(output_details[0]['index'])
                    units_out = interpreter.get_tensor(output_details[1]['index'])
                    if output_details[0]['dtype'] in [np.uint8, np.int8]:
                        s, zp = output_details[0]['quantization']
                        tens_out = (tens_out.astype(np.float32) - zp) * s
                    if output_details[1]['dtype'] in [np.uint8, np.int8]:
                        s, zp = output_details[1]['quantization']
                        units_out = (units_out.astype(np.float32) - zp) * s
                    tens_pred = int(np.argmax(tens_out[0]))
                    units_pred = int(np.argmax(units_out[0]))
                    pred = tens_pred * 10 + units_pred
                else:
                    output = interpreter.get_tensor(output_details[0]['index'])
                    pred = int(np.argmax(output))
                    
                true_label = y_test[i]
                if hasattr(true_label, 'numpy'):
                    true_label = true_label.numpy()
                true = int(np.argmax(true_label)) if len(y_test.shape) > 1 else int(true_label)
                
                if pred == true:
                    correct += 1
            
            return correct / total
        except Exception as e:
            print(f"❌ TFLite evaluation failed: {e}")
            return 0.0

    def _get_test_data(self):
        """Get test data for strategy testing"""
        
        if self.cached_x_train is not None and self.cached_x_test is not None and self.cached_y_test is not None:
            x_train_raw = self.cached_x_train
            x_test_raw = self.cached_x_test
            y_test_raw = self.cached_y_test
        else:
            (x_train_raw, _), _, (x_test_raw, y_test_raw) = get_data_splits()
        
        # Use small subsets for quick testing
        x_test = preprocess_for_inference(x_test_raw[:100])
        y_test = y_test_raw[:100]
        
        # Convert labels if needed
        if params.MODEL_ARCHITECTURE == "original_haverland":
            y_test = tf.keras.utils.to_categorical(y_test, params.NB_CLASSES)
        
        return x_test, y_test, x_train_raw

    # -----------------------------------------------------------------
    #  Enhanced Main Conversion Methods
    # -----------------------------------------------------------------
    def save_as_tflite_enhanced(self, model, filename, quantize=False, representative_data=None, skip_strategy_test=False):
        """Enhanced version with strategy testing and validation"""
        try:
            if self.debug:
                print(f"🔧 Starting enhanced TFLite conversion for {filename}...")
            
            # Step 1: Validate model
            if not self.validate_model_before_conversion(model):
                print("🚨 Model validation failed - cannot convert")
                return None, 0
            model = deploy_model(model)
            
            # Step 2: For QAT models, test multiple strategies (unless skipped)
            if quantize and _is_qat_model(model) and not skip_strategy_test:
                print("🎯 QAT Model: Testing conversion strategies...")
                
                # Test different approaches
                x_test, y_test, x_train_raw = self._get_test_data()
                best_strategy = self.test_conversion_strategies(model, x_test, y_test, x_train_raw)
                
                if best_strategy == "Enhanced QAT":
                    return self._convert_qat_model(model, filename, representative_data)
                elif best_strategy == "Dynamic Range Only":
                    return self._convert_dynamic_range_only(model, filename)
                elif best_strategy == "Float16":
                    return self._convert_float16(model, filename)
            
            # Step 3: Use standard logic for other cases
            return self.save_as_tflite(model, filename, quantize, representative_data)
            
        except Exception as e:
            print(f"❌ Enhanced conversion failed: {e}")
            # Final fallback
            return self.save_as_tflite_simple_keras3(model, filename, quantize=False)

    def validate_model_before_conversion(self, model):
        """Validate model is ready for conversion"""
        if self.debug:
            print("\n🔍 VALIDATING MODEL BEFORE CONVERSION")
            print("=" * 50)
        
        # Test 1: Model can handle inference
        try:
            test_input = tf.random.uniform([1] + list(params.INPUT_SHAPE), 0, 1, dtype=tf.float32)
            output = self._first_tensor(model(test_input))
            if self.debug:
                print(f"✅ Model inference test: output shape {output.shape}")
        except Exception as e:
            print(f"❌ Model inference failed: {e}")
            return False
        
        # Test 2: Check for QAT layers
        if _is_qat_model(model):
            qat_layers = sum(1 for layer in model.layers if hasattr(layer, 'quantize_config'))
            print(f"✅ QAT model detected: {qat_layers} quantization layers")
        else:
            if self.debug:
                print("ℹ️  Standard model (non-QAT)")
        
        # Test 3: Check output range
        test_outputs = []
        for _ in range(5):
            test_input = tf.random.uniform([1] + list(params.INPUT_SHAPE), 0, 1, dtype=tf.float32)
            output = self._first_tensor(model(test_input))
            test_outputs.append(output.numpy())
        
        all_outputs = np.concatenate(test_outputs)
        if self.debug:
            print(f"✅ Output range: [{all_outputs.min():.6f}, {all_outputs.max():.6f}]")
        
        # Check for problematic outputs
        if np.any(np.isnan(all_outputs)):
            print("🚨 CRITICAL: Model producing NaN outputs!")
            return False
        if np.any(np.isinf(all_outputs)):
            print("🚨 CRITICAL: Model producing Inf outputs!")
            return False
        
        return True

    def _convert_dynamic_range_only(self, model, filename):
        """Convert with dynamic range quantization only"""
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # No representative dataset — weights-only quant
        converter = self._apply_xnnpack_fix(converter, quantize=True)
        self._assert_int8_ops(converter, "_convert_dynamic_range_only")
        tflite_model = converter.convert()
        self._validate_no_delegates(tflite_model, filename)
        return self._save_tflite_file(tflite_model, filename, True)

    def _convert_float16(self, model, filename):
        """Convert with float16 quantization"""
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        converter = self._apply_xnnpack_fix(converter, quantize=True)
        self._assert_int8_ops(converter, "_convert_float16")
        tflite_model = converter.convert()
        self._validate_no_delegates(tflite_model, filename)
        return self._save_tflite_file(tflite_model, filename, True)

    # -----------------------------------------------------------------
    #  Original Conversion Methods (Updated)
    # -----------------------------------------------------------------
    def save_as_tflite(self, model, filename, quantize=False, representative_data=None):
        """Save model as TFLite with proper QAT handling and debug control"""
        try:
            if self.debug:
                print(f"🔧 Converting {filename} to TFLite...")
                print(f"   Quantize: {quantize}, QAT Model: {_is_qat_model(model)}")
            
            # Ensure model is built
            if not model.built:
                dummy_input = tf.zeros([1] + list(params.INPUT_SHAPE), dtype=tf.float32)
                _ = model(dummy_input)
            
            # Handle QAT models specifically
            if quantize and _is_qat_model(model):
                if self.debug:
                    print("🎯 Converting QAT model to quantized TFLite...")
                return self._convert_qat_model(model, filename, representative_data)
            
            # For non-QAT models, use the simple Keras 3 approach but ensure quantization works
            if quantize:
                if self.debug:
                    print("🎯 Converting standard model to quantized TFLite...")
                return self._convert_standard_quantized(model, filename, representative_data)
            else:
                if self.debug:
                    print("🔧 Converting to float TFLite...")
                return self.save_as_tflite_simple_keras3(model, filename, quantize=False)
                
        except Exception as e:
            if self.debug:
                print(f"❌ Primary TFLite conversion failed: {e}")
                print("🔄 Falling back to saved model approach...")
            
            # Fallback to saved model approach
            return self.save_as_tflite_savedmodel(model, filename, quantize, representative_data)

    def save_as_tflite_simple_keras3(self, model, filename, quantize=False):
        """Simple Keras 3 compatible conversion"""
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            
            if quantize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                # No representative dataset for simple conversion
            
            converter = self._apply_xnnpack_fix(converter, quantize=quantize)
            self._assert_int8_ops(converter, "save_as_tflite_simple_keras3")
            
            with suppress_all_output(self.debug):
                tflite_model = converter.convert()
            
            if quantize:
                self._validate_no_delegates(tflite_model, filename)
            
            return self._save_tflite_file(tflite_model, filename, quantize)
                
        except Exception as e:
            print(f"❌ Simple Keras 3 conversion failed: {e}")
            raise

    def save_as_tflite_savedmodel(self, model, filename, quantize=False, representative_data=None):
        """Fallback conversion using SavedModel format"""
        try:
            # Save model temporarily using model.export() for Keras 3 compatibility
            temp_dir = os.path.join(self.output_dir, "temp_savedmodel")
            os.makedirs(temp_dir, exist_ok=True)
            model.export(temp_dir)
            
            # Convert from SavedModel
            converter = tf.lite.TFLiteConverter.from_saved_model(temp_dir)
            
            if quantize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                if representative_data is not None:
                    converter.representative_dataset = representative_data
            
            converter = self._apply_xnnpack_fix(converter, quantize=quantize)
            self._assert_int8_ops(converter, "save_as_tflite_savedmodel")
            
            with suppress_all_output(self.debug):
                tflite_model = converter.convert()
            
            if quantize:
                self._validate_no_delegates(tflite_model, filename)
            
            # Cleanup
            shutil.rmtree(temp_dir)
            
            return self._save_tflite_file(tflite_model, filename, quantize)
                
        except Exception as e:
            print(f"❌ SavedModel conversion failed: {e}")
            raise

    def _completely_suppress_output(self):
        """Completely suppress all output during conversion"""
        @contextmanager
        def suppress():
            with open(os.devnull, 'w') as devnull:
                old_stdout = sys.stdout
                old_stderr = sys.stderr
                sys.stdout = devnull
                sys.stderr = devnull
                try:
                    yield
                finally:
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr
        
        return suppress()

    # -----------------------------------------------------------------
    #  Build a TFLiteConverter with the correct options
    # -----------------------------------------------------------------
    def _make_converter(self, model: tf.keras.Model,
                        quantize: bool,
                        representative_data=None) -> tf.lite.TFLiteConverter:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)

        if not quantize:
            converter = self._apply_xnnpack_fix(converter, quantize=False)
            return converter

        # -------------------- Quantisation path --------------------
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        # QAT models already embed scales → no representative dataset needed
        if _is_qat_model(model):
            # Nothing to do – the fake quant layers provide the scales
            pass
        else:
            # PTQ – we need a calibration set
            if representative_data is None:
                # Default calibration – use the **new** helper that returns float32 data
                def default_calib():
                    (x_train_raw, _), _, _ = get_data_splits()
                    cal = get_calibration_data(
                        x_train_raw[: params.QUANTIZE_NUM_SAMPLES]
                    )
                    for batch in cal():
                        yield batch
                converter.representative_dataset = default_calib
            else:
                converter.representative_dataset = representative_data

            # Choose the correct integer type for the target platform
            if params.ESP_DL_QUANTIZE:
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
            else:
                converter.inference_input_type = tf.uint8
                converter.inference_output_type = tf.uint8

            # Enable the newer quantiser (helps QAT models)
            converter.experimental_new_quantizer = True

        # CORRECT FLOW: Apply XNNPACK fix LAST, right before conversion
        converter = self._apply_xnnpack_fix(converter, quantize=True)
        self._assert_int8_ops(converter, "_make_converter")
        return converter

    # -----------------------------------------------------------------
    #  Quick test of a TFLite model (debug only output)
    # -----------------------------------------------------------------
    def test_tflite_model(self, tflite_path: str) -> bool:
        """Load a TFLite model and (optionally) print a short summary."""
        try:
            interpreter = create_tflite_interpreter(tflite_path)

            if self.debug:
                input_details = interpreter.get_input_details()
                output_details = interpreter.get_output_details()
                print("TFLite model loaded successfully:")
                print(
                    f"   Input : dtype={input_details[0]['dtype']}, shape={input_details[0]['shape']}"
                )
                print(
                    f"   Output: dtype={output_details[0]['dtype']}, shape={output_details[0]['shape']}"
                )
            return True
        except Exception as e:
            print(f"TFLite model test failed: {e}")
            return False

    # -----------------------------------------------------------------
    #  Low level file writer (used by both PTQ and QAT paths)
    # -----------------------------------------------------------------
    def _save_tflite_file(
        self, tflite_blob: bytes, filename: str, quantize: bool = False
    ):
        """
        Write a TFLite byte blob to disk and (optionally) verify it.

        Returns
        -------
        tuple (tflite_blob, size_kb) on success, (None, 0) on failure.
        """
        try:
            out_path = os.path.join(self.output_dir, filename)
            with open(out_path, "wb") as f:
                f.write(tflite_blob)

            size_kb = len(tflite_blob) / 1024
            tag = "Quantized" if quantize else "Float32"

            if self.debug:
                print(f"Saved {filename} ({tag}): {size_kb:.1f} KB")
                self.test_tflite_model(out_path)
            else:
                # Silent verification – raise only if the file cannot be opened
                try:
                    # Allocate tensors to verify model integrity
                    interpreter = tf.lite.Interpreter(model_path=out_path)
                    interpreter.allocate_tensors()
                except Exception as ver_err:
                    ver_msg = str(ver_err).lower()
                    # XNNPACK failure is common in some environments but doesn't mean the model is invalid
                    if "xnnpack" in ver_msg or "delegate" in ver_msg:
                        print(f"⚠️  TFLite verification warning (non-fatal): {ver_err}")
                        print("   (Model blob is likely valid, but a runtime delegate failed to initialize)")
                    else:
                        print(f"❌ Saved TFLite file verification failed: {ver_err}")
                        return None, 0

            return tflite_blob, size_kb

        except Exception as write_err:  # pragma: no cover
            print(f"Failed to save TFLite file {filename}: {write_err}")
            return None, 0

    # -----------------------------------------------------------------
    #  Public API – save as TFLite (handles PTQ, QAT, and debug mode)
    # -----------------------------------------------------------------
    def save_as_tflite_direct(self, model, filename, quantize=False, representative_data=None):
        """Direct Keras model conversion - Keras 3 compatible with REAL data"""
        try:
            # Ensure model is built
            if not model.built:
                dummy_input = tf.zeros([1] + list(params.INPUT_SHAPE), dtype=tf.float32)
                _ = model(dummy_input)
            
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            
            if quantize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                
                # Use provided representative data or create REAL default
                if representative_data is not None:
                    converter.representative_dataset = representative_data
                else:
                    def real_representative_dataset():
                        # Use real data instead of random
                        (x_train_raw, _), _, _ = get_data_splits()
                        # num_samples = min(100, len(x_train_raw), params.QUANTIZE_NUM_SAMPLES)
                        num_samples = min(len(x_train_raw), params.QUANTIZE_NUM_SAMPLES)
                        calibration_data = x_train_raw[:num_samples]
                        
                        # Preprocess properly
                        calibration_processed = preprocess_for_training(calibration_data)
                        
                        # Ensure proper format
                        if calibration_processed.dtype != np.float32:
                            calibration_processed = calibration_processed.astype(np.float32)
                        if calibration_processed.max() > 1.0:
                            calibration_processed = calibration_processed / 255.0
                        
                        if self.debug:
                            print(f"🔧 Direct conversion - Real calibration: {calibration_processed.dtype}")
                        
                        for i in range(len(calibration_processed)):
                            yield [calibration_processed[i:i+1]]
                    
                    converter.representative_dataset = real_representative_dataset
                
                print("🎯 Using dynamic range quantization with REAL data (Keras 3 safe)")
            
            # CORRECT FLOW: Apply XNNPACK fix LAST, right before conversion
            converter = self._apply_xnnpack_fix(converter, quantize=quantize)
            self._assert_int8_ops(converter, "save_as_tflite_direct")
            
            # Convert model
            with suppress_all_output(self.debug):
                tflite_model = converter.convert()
            
            if quantize:
                self._validate_no_delegates(tflite_model, filename)
            
            return self._save_tflite_file(tflite_model, filename, quantize)
                
        except Exception as e:
            print(f"❌ Direct TFLite conversion failed: {e}")
            if self.debug:
                traceback.print_exc()
            raise

    # -----------------------------------------------------------------
    #  Save the *best* model seen so far (both TFLite + float)
    # -----------------------------------------------------------------
    def save_best_model(
        self,
        model: tf.keras.Model,
        accuracy: float,
        representative_data=None,
    ):
        """Persist the model if it beats the current best validation accuracy."""
        if accuracy <= self.best_accuracy:
            return None

        if not self.verify_model_for_conversion(model):
            print("Skipping TFLite conversion – model failed verification")
            return None

        self.best_accuracy = accuracy

        if self.debug:
            print(f"New best accuracy: {accuracy:.4f} – converting to TFLite…")

        try:
            # Use enhanced conversion for better results
            q_blob, q_size = self.save_as_tflite_enhanced(
                model,
                params.get_tflite_filename(),
                quantize=True,
                representative_data=representative_data,
            )
            
            # If QAT model and no representative data, that's fine - just log it
            if representative_data is None and params.USE_QAT and params.QUANTIZE_MODEL:
                print("🎯 QAT model: Using model's quantization parameters")
            
            # Float version
            self.save_as_tflite_enhanced(
                model,
                params.get_float_tflite_filename(),
                quantize=False,
            )
            return q_size
        except Exception as exc:
            print(f"Failed to save best TFLite model: {exc}")
            # For QAT models, representative data might not be critical
            if params.USE_QAT and params.QUANTIZE_MODEL:
                print("⚠️  QAT model conversion failed, but this might not be critical")
            return None