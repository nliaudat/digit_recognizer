"""
benchmark/predictor.py
======================
TFLite inference logic extracted from bench_predict.py.

Provides:
  - TFLiteDigitPredictor — load and run inference on TFLite models
  - get_model_metadata — extract model metadata
  - is_valid_tflite_model — validate TFLite file integrity
"""

import logging
import os
import re
from pathlib import Path

import numpy as np

from utils.model_distiller_utils import create_tflite_interpreter
from utils.preprocess import preprocess_for_inference

logger = logging.getLogger(__name__)


class TFLiteDigitPredictor:
    """Load a TFLite model and run inference on digit images.

    Supports multi-head models (e.g. v41) where the output is split across
    two 10-class tensors that must be combined: digit = tens * 10 + units.

    Multi-head detection is automatic when:
      - len(output_details) == 2
      - each output_detail shape[-1] == 10
      - the model name contains 'v41' or 'v42'

    Can also be set explicitly via the `multi_head` attribute.
    Head tensors are resolved by NAME (not position), so TFLite converter
    reordering does not silently swap integer and decimal outputs.
    """

    def __init__(self, model_path):
        self.model_path = model_path
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.multi_head = None  # None = auto-detect
        self.last_scores = None  # raw output of the last prediction (dequantized, before any softmax)
        self.load_model()

    def load_model(self):
        """Load TFLite model"""
        logger.info(f"Loading TFLite model: {self.model_path}")

        self.interpreter = create_tflite_interpreter(self.model_path)

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        logger.info(f"Input shape: {self.input_details[0]['shape']}")
        logger.info(f"Input type: {self.input_details[0]['dtype']}")
        logger.info(f"Output count: {len(self.output_details)}")
        for i, od in enumerate(self.output_details):
            logger.info(f"Output {i}: shape={od['shape']}, dtype={od['dtype']}")

        # Auto-detect multi-head (v41 / v42); respect explicit self.multi_head if set
        stem = Path(self.model_path).stem.lower()
        is_multihead_model = self.multi_head if self.multi_head is not None else ('v41' in stem or 'v42' in stem)
        has_two_10way = sum(
            1 for od in self.output_details
            if len(od['shape']) > 0 and od['shape'][-1] == 10
        ) >= 2
        if is_multihead_model and has_two_10way:
            self.multi_head = True
            self.idx_int = None  # resolved by name resolution below
            self.idx_dec = None
            self.q_int = None  # dequant params for integer/tens head
            self.q_dec = None  # dequant params for decimal/units head
            # Resolve head indices by NAME (substring match), not position.
            # TFLite may decorate output names (e.g. 'serving_default_tens_probs:0')
            # so we use substring matching rather than exact names.
            # v41: tens_probs / units_probs ;  v42: integer_probs / decimal_probs
            def _head_by_substr(head_map, substr):
                """Return detail for output whose name contains substr, else None."""
                for name, detail in head_map.items():
                    name_str = name.decode('utf-8') if isinstance(name, bytes) else name
                    if substr in name_str:
                        return detail
                return None

            head_map = {od['name']: od for od in self.output_details}
            det_int = _head_by_substr(head_map, 'integer_probs')
            det_dec = _head_by_substr(head_map, 'decimal_probs')
            if det_int is None or det_dec is None:
                det_int = _head_by_substr(head_map, 'tens_probs')
                det_dec = _head_by_substr(head_map, 'units_probs')
            is_v42_12 = False
            if det_int is None or det_dec is None:
                # Generic converter names: recover each output's Keras position.
                # v41: [tens, units]; v42: [integer, decimal, decimal_head_0..9]
                by_pos = self._outputs_by_keras_position()
                det_int, det_dec = by_pos[0], by_pos[1]
                if len(by_pos) == 12:
                    is_v42_12 = True
                    head_map = {f'decimal_head_{i}_probs': by_pos[i + 2] for i in range(10)}
            elif len(self.output_details) >= 12:
                # v42 12-output detection: check for decimal_head_0_probs in output names
                det_0 = _head_by_substr(head_map, 'decimal_head_0_probs')
                det_9 = _head_by_substr(head_map, 'decimal_head_9_probs')
                is_v42_12 = det_0 is not None and det_9 is not None

            if is_v42_12:
                # Store indices for all 10 individual decimal heads.
                # The predictor reads integer_probs, then selects decimal_head_{int_pred}_probs.
                self.idx_int = det_int['index']
                _dtype_int = det_int['dtype']
                self.q_int = det_int.get('quantization', (None, None)) if _dtype_int in [np.uint8, np.int8] else None
                self.idx_dec = None  # not used; replaced by idx_dec_heads
                self.q_dec = None
                self.idx_dec_heads = []
                self.q_dec_heads = []
                for i in range(10):
                    det_i = _head_by_substr(head_map, f'decimal_head_{i}_probs')
                    if det_i is None:
                        raise ValueError(
                            f"v42 12-output model expected decimal_head_{i}_probs but "
                            f"it was not found in output tensor names."
                        )
                    self.idx_dec_heads.append(det_i['index'])
                    _dtype = det_i['dtype']
                    self.q_dec_heads.append(det_i.get('quantization', (None, None)) if _dtype in [np.uint8, np.int8] else None)
                logger.info(f"🔀 v42 12-output model: integer@{self.idx_int} + 10 decimal heads ({stem})")
            else:
                self.idx_int = det_int['index']
                self.idx_dec = det_dec['index']
                _dtype_int = det_int['dtype']
                _dtype_dec = det_dec['dtype']
                self.q_int = det_int.get('quantization', (None, None)) if _dtype_int in [np.uint8, np.int8] else None
                self.q_dec = det_dec.get('quantization', (None, None)) if _dtype_dec in [np.uint8, np.int8] else None
                self.idx_dec_heads = None
                self.q_dec_heads = None
                logger.info(f"🔀 Multi-head model detected: integer@{self.idx_int} decimal@{self.idx_dec} ({stem})")
        else:
            self.multi_head = False

    def _outputs_by_keras_position(self):
        """Return output details ordered as the Keras model's outputs.

        Uses the signature keys (``output_N``) or ``Identity_N`` names. The
        ``PartitionedCall:N`` suffix and the list order are not reliable.
        """
        expected = list(range(len(self.output_details)))
        by_index = {od['index']: od for od in self.output_details}

        signatures = getattr(self.interpreter, 'get_signature_list', dict)()
        for key in signatures:
            details = self.interpreter.get_signature_runner(key).get_output_details()
            found = {}
            for name, detail in details.items():
                match = re.fullmatch(r'output_(\d+)', name)
                if match and detail['index'] in by_index:
                    found[int(match.group(1))] = by_index[detail['index']]
            if sorted(found) == expected:
                return [found[i] for i in expected]

        found = {}
        for od in self.output_details:
            match = re.fullmatch(r'Identity(?:_(\d+))?', od['name'])
            if match:
                found[int(match.group(1) or 0)] = od
        if sorted(found) == expected:
            return [found[i] for i in expected]

        raise ValueError(
            "Cannot tell which multi-head output is which from names "
            f"{[od['name'] for od in self.output_details]} in {self.model_path}"
        )

    def predict(self, image, debug=False):
        """Predict digit from image using TFLite, returns (prediction, confidence, output_vector)."""
        # Preprocess image
        processed_image = preprocess_for_inference(image)

        # Handle channel mismatch
        expected_channels = self.input_details[0]['shape'][3]
        if len(processed_image.shape) == 3 and processed_image.shape[2] == 1 and expected_channels == 3:
            processed_image = np.repeat(processed_image, 3, axis=2)

        # Add batch dimension if not already present
        if len(processed_image.shape) == 3:
            input_data = np.expand_dims(processed_image, axis=0)
        else:
            input_data = processed_image

        # Robustly ensure input is scaled correctly based on what this specific model expects
        expected_dtype = self.input_details[0]['dtype']
        if expected_dtype == np.uint8:
            if input_data.dtype == np.float32 and input_data.max() <= 1.01:
                input_data = np.clip(np.round(input_data * 255.0), 0, 255).astype(np.uint8)
            else:
                input_data = input_data.astype(np.uint8)
        elif expected_dtype == np.int8:
            if input_data.dtype == np.float32 and input_data.max() <= 1.01:
                input_data = np.clip(np.round(input_data * 255.0 - 128.0), -128, 127).astype(np.int8)
            elif input_data.dtype == np.uint8:
                input_data = (input_data.astype(np.int32) - 128).astype(np.int8)
            else:
                input_data = input_data.astype(np.int8)
        else:
            # Model expects float32 input. The preprocessor may have returned
            # uint8 [0,255] or int8 [-128,127] depending on global config flags
            # (QUANTIZE_MODEL, ESP_DL_QUANTIZE). Convert correctly to [0,1].
            if input_data.dtype == np.int8:
                # ESP-DL preprocessed: int8 [-128,127] → float32 [0,1]
                input_data = (input_data.astype(np.float32) + 128.0) / 255.0
            elif input_data.dtype == np.uint8:
                # Standard quant preprocessed: uint8 [0,255] → float32 [0,1]
                input_data = input_data.astype(np.float32) / 255.0
            else:
                input_data = input_data.astype(np.float32)
                if input_data.max() > 1.0:
                    input_data = input_data / 255.0

        # Verify shape matches expected input shape
        expected_shape = self.input_details[0]['shape']
        if input_data.shape != tuple(expected_shape):
            if input_data.size == np.prod(expected_shape):
                input_data = input_data.reshape(expected_shape)
            else:
                return -1, 0.0, np.zeros(self.output_details[0]['shape'][-1], dtype=np.float32)

        try:
            # Set input tensor
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)

            # Run inference
            self.interpreter.invoke()

            # ── Multi-head (v41/v42) path: read both head outputs ──
            if self.multi_head and len(self.output_details) >= 2:
                # Read integer head by resolved index (name-based, survives converter reordering)
                int_data = self.interpreter.get_tensor(self.idx_int)
                if self.q_int is not None and self.q_int[0] is not None and self.q_int[0] > 0.0:
                    s, zp = self.q_int
                    int_data = (int_data.astype(np.float32) - zp) * s
                int_vec = int_data[0]
                int_is_softmax = (np.isclose(np.sum(int_vec), 1.0, atol=0.02)
                                  and np.all(int_vec >= -0.05) and np.all(int_vec <= 1.05))
                if not int_is_softmax:
                    int_vec = np.exp(int_vec - np.max(int_vec)) / np.sum(np.exp(int_vec - np.max(int_vec)))
                int_pred = int(np.argmax(int_vec))

                # Decimal: use individual heads for v42 12-output, marginal decimal_probs otherwise
                if self.idx_dec_heads:
                    # v42 12-output: select conditional decimal head
                    dec_data = self.interpreter.get_tensor(self.idx_dec_heads[int_pred])
                    q_dec = self.q_dec_heads[int_pred]
                elif self.idx_dec is not None:
                    dec_data = self.interpreter.get_tensor(self.idx_dec)
                    q_dec = self.q_dec
                else:
                    # No dec head available — return error placeholder
                    output_vector = np.zeros(100, dtype=np.float32)
                    output_vector[int_pred * 10] = 1.0
                    return int_pred * 10, 0.0, output_vector

                if q_dec is not None and q_dec[0] is not None and q_dec[0] > 0.0:
                    s, zp = q_dec
                    dec_data = (dec_data.astype(np.float32) - zp) * s
                dec_vec = dec_data[0]
                dec_is_softmax = (np.isclose(np.sum(dec_vec), 1.0, atol=0.02)
                                  and np.all(dec_vec >= -0.05) and np.all(dec_vec <= 1.05))
                if not dec_is_softmax:
                    dec_vec = np.exp(dec_vec - np.max(dec_vec)) / np.sum(np.exp(dec_vec - np.max(dec_vec)))
                dec_pred = int(np.argmax(dec_vec))

                prediction = int_pred * 10 + dec_pred
                # Combined confidence: min of both head confidences (bottleneck)
                confidence = float(min(np.max(int_vec), np.max(dec_vec)))
                output_vector = np.zeros(100, dtype=np.float32)
                output_vector[prediction] = 1.0  # one-hot for the combined class
                self.last_scores = output_vector

                return prediction, confidence, output_vector

            # ── Standard single-head path ──
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])

            # Handle output quantization if needed
            if self.output_details[0]['dtype'] in [np.uint8, np.int8]:
                output_scale, output_zero_point = self.output_details[0]['quantization']
                output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale

            # Autodetect if output is logits or softmax
            output_vector = output_data[0]
            self.last_scores = np.array(output_vector, dtype=np.float32)
            output_sum = np.sum(output_vector)
            is_softmax = np.isclose(output_sum, 1.0, atol=0.02) and np.all(output_vector >= -0.05) and np.all(output_vector <= 1.05)

            if not is_softmax:
                # Use a numerically stable softmax implementation
                exp_data = np.exp(output_vector - np.max(output_vector))
                output_vector = exp_data / np.sum(exp_data)

            # Get prediction and confidence
            prediction = np.argmax(output_vector)
            confidence = np.max(output_vector)

            return prediction, confidence, output_vector

        except Exception as e:
            return -1, 0.0, np.zeros(self.output_details[0]['shape'][-1], dtype=np.float32)

    def predict_esp32(self, image, debug=False, noise_rng=None):
        """Simulate ESP32 TFLite Micro inference with real uint8/int8 I/O.

        Unlike predict(), which feeds preprocessed float32 [0,1] and lets the
        Python TFLite interpreter handle quantization transparently, this
        method mimics what ESP32 firmware actually does:

          1. Converts input to the EXACT integer dtype the model expects
             (uint8 or int8) — just like the raw camera bytes + conversion on
             the ESP32.
          2. With noise_rng (a numpy Generator), adds ±1 noise to the pixels to
             imitate a camera sensor. Off by default: it is a robustness test,
             not a measurement on an ESP32.
          3. Feeds the raw integer tensor — no float32 round-trip.
          4. Reads the raw integer output tensor and dequantizes it using
             the model's scale/zero_point.
          5. Applies softmax if the dequantized output is logits.

        This gives a realistic benchmark of what the ESP32 would actually
        produce, rather than the float32 performance of the same weights.
        """
        processed_image = preprocess_for_inference(image)

        # Handle channel mismatch
        expected_channels = self.input_details[0]['shape'][3]
        if len(processed_image.shape) == 3 and processed_image.shape[2] == 1 and expected_channels == 3:
            processed_image = np.repeat(processed_image, 3, axis=2)

        # Add batch dimension if not already present
        if len(processed_image.shape) == 3:
            input_data = np.expand_dims(processed_image, axis=0)
        else:
            input_data = processed_image

        expected_dtype = self.input_details[0]['dtype']

        # ── Stage 1: Convert to the exact integer dtype the model expects ──
        # ESP32 camera produces uint8 [0,255]. If the model expects uint8,
        # feed it directly. If it expects int8, subtract 128.
        if expected_dtype == np.uint8:
            # Model accepts raw camera bytes
            if input_data.dtype == np.float32 and input_data.max() <= 1.01:
                input_data = np.clip(np.round(input_data * 255.0), 0, 255).astype(np.uint8)
            elif input_data.dtype == np.int8:
                # int8 [-128,127] → uint8 [0,255]  (modulo cast is wrong!)
                input_data = (input_data.astype(np.int32) + 128).astype(np.uint8)
            else:
                input_data = input_data.astype(np.uint8)
            # Sensor noise (±1 on uint8)
            if noise_rng is not None:
                noise = noise_rng.integers(-1, 2, size=input_data.shape, dtype=np.int16)
                input_data = np.clip(input_data.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        elif expected_dtype == np.int8:
            # Model expects int8 [-128, 127] (ESP-DL path)
            if input_data.dtype == np.float32 and input_data.max() <= 1.01:
                input_uint8 = np.clip(np.round(input_data * 255.0), 0, 255).astype(np.uint8)
            elif input_data.dtype == np.int8:
                # int8 [-128,127] → uint8 [0,255]  (modulo cast is wrong!)
                input_uint8 = (input_data.astype(np.int32) + 128).astype(np.uint8)
            else:
                input_uint8 = input_data.astype(np.uint8)
            # Sensor noise (±1 on uint8)
            if noise_rng is not None:
                noise = noise_rng.integers(-1, 2, size=input_uint8.shape, dtype=np.int16)
                input_uint8 = np.clip(input_uint8.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            input_data = (input_uint8.astype(np.int32) - 128).astype(np.int8)

        else:
            # Float model: scale to [0,1], as predict() does
            if input_data.dtype == np.int8:
                input_data = (input_data.astype(np.float32) + 128.0) / 255.0
            elif input_data.dtype == np.uint8:
                input_data = input_data.astype(np.float32) / 255.0
            if noise_rng is not None:
                input_data = input_data + noise_rng.normal(0, 1.0 / 255.0, size=input_data.shape)
            input_data = input_data.astype(np.float32)

        # Verify shape
        expected_shape = self.input_details[0]['shape']
        if input_data.shape != tuple(expected_shape):
            if input_data.size == np.prod(expected_shape):
                input_data = input_data.reshape(expected_shape)
            else:
                return -1, 0.0, np.zeros(self.output_details[0]['shape'][-1], dtype=np.float32)

        try:
            # ── Stage 2: Run inference ──
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
            self.interpreter.invoke()

            # ── Multi-head (v41/v42) ESP32 path ──
            if self.multi_head and len(self.output_details) >= 2:
                int_data = self.interpreter.get_tensor(self.idx_int)
                if self.q_int is not None and self.q_int[0] is not None and self.q_int[0] > 0.0:
                    s, zp = self.q_int
                    int_data = (int_data.astype(np.float32) - zp) * s
                int_vec = int_data[0]
                int_is_sm = np.isclose(np.sum(int_vec), 1.0, atol=0.02) and np.all(int_vec >= -0.05) and np.all(int_vec <= 1.05)
                if not int_is_sm:
                    int_vec = np.exp(int_vec - np.max(int_vec)) / np.sum(np.exp(int_vec - np.max(int_vec)))
                int_pred = int(np.argmax(int_vec))

                # Decimal: use individual heads for v42 12-output, marginal decimal_probs otherwise
                if self.idx_dec_heads:
                    dec_data = self.interpreter.get_tensor(self.idx_dec_heads[int_pred])
                    q_dec = self.q_dec_heads[int_pred]
                elif self.idx_dec is not None:
                    dec_data = self.interpreter.get_tensor(self.idx_dec)
                    q_dec = self.q_dec
                else:
                    output_vector = np.zeros(100, dtype=np.float32)
                    output_vector[int_pred * 10] = 1.0
                    return int_pred * 10, 0.0, output_vector

                if q_dec is not None and q_dec[0] is not None and q_dec[0] > 0.0:
                    s, zp = q_dec
                    dec_data = (dec_data.astype(np.float32) - zp) * s
                dec_vec = dec_data[0]
                dec_is_sm = np.isclose(np.sum(dec_vec), 1.0, atol=0.02) and np.all(dec_vec >= -0.05) and np.all(dec_vec <= 1.05)
                if not dec_is_sm:
                    dec_vec = np.exp(dec_vec - np.max(dec_vec)) / np.sum(np.exp(dec_vec - np.max(dec_vec)))
                dec_pred = int(np.argmax(dec_vec))

                prediction = int_pred * 10 + dec_pred
                confidence = float(min(np.max(int_vec), np.max(dec_vec)))
                output_vector = np.zeros(100, dtype=np.float32)
                output_vector[prediction] = 1.0
                self.last_scores = output_vector
                return prediction, confidence, output_vector

            # ── Standard single-head ESP32 path ──
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])

            # ── Stage 3: Dequantize output ──
            if self.output_details[0]['dtype'] in [np.uint8, np.int8]:
                output_scale, output_zero_point = self.output_details[0]['quantization']
                output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale

            # Autodetect if output is logits or softmax
            output_vector = output_data[0]
            self.last_scores = np.array(output_vector, dtype=np.float32)
            output_sum = np.sum(output_vector)
            is_softmax = np.isclose(output_sum, 1.0, atol=0.02) and np.all(output_vector >= -0.05) and np.all(output_vector <= 1.05)

            if not is_softmax:
                exp_data = np.exp(output_vector - np.max(output_vector))
                output_vector = exp_data / np.sum(exp_data)

            prediction = np.argmax(output_vector)
            confidence = np.max(output_vector)

            return prediction, confidence, output_vector

        except Exception as e:
            return -1, 0.0, np.zeros(self.output_details[0]['shape'][-1], dtype=np.float32)

    @property
    def is_quantized(self):
        """True when the model takes integer pixels."""
        return self.input_details[0]['dtype'] in (np.uint8, np.int8)

    @property
    def num_classes(self):
        """Get the number of classes this model was trained to predict.

        For multi-head v41: each head is 10-class, but combined output is 100-class.
        """
        if self.multi_head:
            return 100
        return self.output_details[0]['shape'][-1]


def get_model_metadata(model_path):
    """
    Extract multiple metadata items from a TFLite model in a single pass
    to avoid redundant interpreter allocations.
    Returns: (output_type, parameters_count)
    """
    try:
        interpreter = create_tflite_interpreter(model_path)
        interpreter.allocate_tensors()

        # 1. Detect output type
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Prepare zero input
        input_shape = input_details[0]['shape']
        input_dtype = input_details[0]['dtype']
        input_data = np.zeros(input_shape, dtype=input_dtype)

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        output_data = interpreter.get_tensor(output_details[0]['index'])

        # Handle output quantization if present
        if output_details[0]['dtype'] in [np.uint8, np.int8]:
            output_scale, output_zero_point = output_details[0]['quantization']
            output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale

        output_vector = output_data[0]
        output_sum = np.sum(output_vector)

        # Heuristic: Softmax sums to 1.0 and elements are within [0, 1]
        is_softmax = np.isclose(output_sum, 1.0, atol=0.02) and np.all(output_vector >= -0.05) and np.all(output_vector <= 1.05)

        # 2. Count parameters
        total_params = 0
        tensor_details = interpreter.get_tensor_details()
        for tensor in tensor_details:
            has_buffer = 'buffer' in tensor and tensor['buffer'] > 0
            if not has_buffer:
                try:
                    t_data = interpreter.get_tensor(tensor['index'])
                    if t_data is not None and np.any(t_data != 0):
                        has_buffer = True
                except:
                    pass
            if has_buffer:
                shape = tensor['shape']
                if shape is not None and len(shape) > 0:
                    total_params += int(np.prod(shape))

        # Determine the suffix (quant vs float)
        is_quant = input_dtype in [np.int8, np.uint8]
        if not is_quant:
            path_lower = model_path.lower()
            if 'qat' in path_lower or 'quant' in path_lower:
                is_quant = True

        q_suffix = " (quant)" if is_quant else " (float)"
        output_type = ("softmax" if is_softmax else "logits") + q_suffix

        return output_type, total_params
    except Exception as e:
        return "unknown", 0


def get_model_parameters_count(model_path):
    """Legacy helper - use get_model_metadata for efficiency"""
    _, count = get_model_metadata(model_path)
    return count


def get_model_output_type(model_path):
    """Legacy helper - use get_model_metadata for efficiency"""
    mtype, _ = get_model_metadata(model_path)
    return mtype


def is_valid_tflite_model(model_path):
    """Check if a TFLite model file is valid and can be loaded."""
    try:
        interpreter = create_tflite_interpreter(model_path)
        interpreter.allocate_tensors()
        return True
    except Exception as e:
        if "Flex" in str(e) or "Select TensorFlow op(s)" in str(e):
            logger.warning(f"Skipping GPU-only or Flex-dependent model {os.path.basename(model_path)}")
        else:
            logger.error(f"Invalid TFLite model {os.path.basename(model_path)}: {str(e).split(chr(10))[0][:150]}...")
        return False