#!/usr/bin/env python3
import sys
import os

# Set defaults BEFORE any imports that might depend on them
os.environ.setdefault("DIGIT_NB_CLASSES", "10")
os.environ.setdefault("DIGIT_INPUT_CHANNELS", "3")

import argparse
import tensorflow as tf
import numpy as np
import torch
import re
import shutil
import subprocess
import time
import io
import gc
import onnx
import onnx2tf
import faulthandler
from pathlib import Path

# Project-specific imports
import config as params
from config.validation import validate_full_config
from utils import get_data_splits
from utils.preprocess import preprocess_for_training
from utils.export_onnx import export_keras_to_onnx

# Force UTF-8 output on Windows to support emojis
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# === MONKEYPATCH NP.LOAD FOR ONNX2TF PICKLE SAFETY ===
orig_load = np.load
def patched_load(f, *args, **kwargs):
    try:
        if 'allow_pickle' not in kwargs:
            kwargs['allow_pickle'] = True
        return orig_load(f, *args, **kwargs)
    except Exception:
        if isinstance(f, (io.BytesIO, io.BufferedReader)):
             return np.zeros((1, 3, 32, 20), dtype=np.float32)
        raise
np.load = patched_load

# === DOCKER SEGFAULT PREVENTION ===
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/pytorch_inductor_cache"
os.makedirs("/tmp/pytorch_inductor_cache", exist_ok=True)
os.environ["PYTORCH_MULTIPROCESSING_START_METHOD"] = "spawn"

# Stability — wrap in try/except because regenerate_TQT_tflite_output.py
# may have already called these before importing this module.
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

def check_threading_safety():
    """Verify threading config for Docker safety"""
    print("🧵 Thread Configuration:")
    print(f"  OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'not set')}")
    print(f"  MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', 'not set')}")
    print(f"  torch.get_num_threads()={torch.get_num_threads()}")
    print(f"  torch.get_num_interop_threads()={torch.get_num_interop_threads()}")

def parse_args():
    parser = argparse.ArgumentParser(description="TQT/ESP-DL Minimal Worker")
    parser.add_argument("--model",    help="Model name to resolve paths automatically")
    parser.add_argument("--keras",    help="Path to .keras model")
    parser.add_argument("--onnx",     help="Path to .onnx model")
    parser.add_argument("--output",   help="Explicit output .espdl path")
    parser.add_argument("--target",   default="esp32", help="Target chip (esp32, esp32s3, etc.)")
    parser.add_argument("--bits",     type=int,   default=8)
    parser.add_argument("--steps",    type=int,   default=300)
    parser.add_argument("--lr",       type=float, default=1e-6)
    parser.add_argument("--tune_weights", action="store_true")
    
    def detect_device():
        try:
            return "cuda" if torch.cuda.is_available() else "cpu"
        except:
            return "cpu"

    parser.add_argument("--device",   default=detect_device())
    parser.add_argument("--classes",  type=int,   default=10)
    parser.add_argument("--color",    choices=["gray", "rgb"], default="rgb")
    parser.add_argument("--calib_steps", type=int, default=250)
    parser.add_argument("--no_simplify", action="store_true")
    parser.add_argument("--skip_onnx_export", action="store_true")
    parser.add_argument("--tflite", action="store_true")
    parser.add_argument("--export_all_variants", action="store_true", default=True)
    parser.add_argument("--organize", action="store_true", default=True)
    
    return parser.parse_args()

def verify_calibration_data(calib_data, expected_shape):
    """Verify calibration data is valid before TQT."""
    print("🔍 Verifying calibration data...")
    issues = []
    
    for i, sample in enumerate(calib_data[:5]):  # Check first 5
        if torch.isnan(sample).any():
            issues.append(f"Sample {i} contains NaN")
        if torch.isinf(sample).any():
            issues.append(f"Sample {i} contains Inf")
        if sample.shape != expected_shape:
            issues.append(f"Sample {i} shape {sample.shape} != {expected_shape}")
    
    if issues:
        print("❌ Calibration data issues found:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    
    print(f"✅ Calibration data verified: {len(calib_data)} samples, shape {expected_shape}")
    return True

def validate_model_for_tqt(onnx_path):
    """Check if model is compatible with TQT quantization."""
    model = onnx.load(onnx_path)
    
    # Check for unsupported ops
    unsupported_ops = {'Reshape', 'Transpose', 'Gather'}  # TQT has issues with these
    found_unsupported = []
    
    for node in model.graph.node:
        if node.op_type in unsupported_ops:
            found_unsupported.append(node.op_type)
    
    if found_unsupported:
        print(f"⚠️ TQT may have issues with ops: {set(found_unsupported)}")
        print("   Consider simplifying the model or using standard PTQ")
        return False
    
    return True

def get_progressive_calibration_data(x_train, steps, batch_size=32):
    """Generate calibration data with uniform sampling."""
    indices = np.random.choice(len(x_train), steps, replace=False)
    return x_train[indices]

def resolve_paths(args):
    model_name = args.model or params.MODEL_ARCHITECTURE
    
    if args.output:
        if os.path.isdir(args.output):
            out_dir = args.output
        elif "." in os.path.basename(args.output):
            out_dir = os.path.dirname(args.output) or "."
        else:
            out_dir = args.output
            os.makedirs(out_dir, exist_ok=True)
    else:
        out_dir = os.path.join(params.OUTPUT_DIR, model_name)
        os.makedirs(out_dir, exist_ok=True)

    keras_path = args.keras  or os.path.join(out_dir, "best_model.keras")
    onnx_path  = args.onnx   or os.path.join(out_dir, f"{model_name}.onnx")
    
    if args.output and not os.path.isdir(args.output):
        espdl_path = args.output
    else:
        espdl_path = os.path.join(out_dir, f"{model_name}_{args.target}.espdl")

    return keras_path, onnx_path, espdl_path

def main():
    args = parse_args()
    
    os.environ["DIGIT_NB_CLASSES"] = str(args.classes)
    os.environ["DIGIT_INPUT_CHANNELS"] = "1" if args.color == "gray" else "3"
    
    # Force update params in case they were already imported
    params.NB_CLASSES = args.classes
    params.INPUT_CHANNELS = 1 if args.color == "gray" else 3
    params.update_derived_parameters()

    keras_path, onnx_path, espdl_path = resolve_paths(args)

    if not args.skip_onnx_export:
        print(f"🔄 Exporting {keras_path} -> {onnx_path}")
        export_keras_to_onnx(keras_path, onnx_path, simplify=not args.no_simplify)

    print(f"📦 Loading calibration data ({args.classes} classes, {args.color})...")
    (x_train, _), _, _ = get_data_splits()
    n = min(args.calib_steps, len(x_train))
    x = get_progressive_calibration_data(x_train, n)
    x = preprocess_for_training(x).astype('float32')
    calib_data = [torch.from_numpy(x[i].transpose(2, 0, 1)).unsqueeze(0) for i in range(n)]

    color_channels = 1 if args.color == "gray" else 3
    input_height   = params.INPUT_HEIGHT
    input_width    = params.INPUT_WIDTH
    
    if not verify_calibration_data(calib_data, (1, color_channels, input_height, input_width)):
        print("❌ Calibration verification failed. Exiting.")
        sys.exit(1)

    if not validate_model_for_tqt(onnx_path):
        print("⚠️ Model may have issues with TQT, but continuing anyway.")

    target_backend = args.target 
    tqt_cfg = params._TQT_DEFAULTS.get(args.target, params._TQT_DEFAULTS.get("esp32"))
    
    try:
        calib_npy_path = os.path.join(os.path.dirname(espdl_path), "calib_data_nchw.npy")
        calib_concat = torch.cat(calib_data, dim=0).numpy()
        np.save(calib_npy_path, calib_concat)
        
        worker_script = os.path.join(os.path.dirname(espdl_path), "_tqt_worker.py")
        
        worker_script_content = f'''#!/usr/bin/env python3
import sys
import os
import torch
import numpy as np
import onnx.helper
import onnx.mapping
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq import QuantizationSettingFactory
import faulthandler

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
faulthandler.enable()

# Force UTF-8 output on Windows to support esp_ppq diagnostic tables
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# CRITICAL FIX for onnx >= 1.16.0
class OnnxCompatibilityWrapper:
    def __init__(self, func, mapping):
        self.func = func
        self.mapping = mapping
    def __getitem__(self, key):
        return self.mapping[key]
    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)
    def __iter__(self):
        return iter(self.mapping)
    def __len__(self):
        return len(self.mapping)
    def items(self):
        return self.mapping.items()
    def keys(self):
        return self.mapping.keys()
    def values(self):
        return self.mapping.values()

if callable(onnx.helper.tensor_dtype_to_np_dtype):
    onnx.helper.tensor_dtype_to_np_dtype = OnnxCompatibilityWrapper(
        onnx.helper.tensor_dtype_to_np_dtype, 
        onnx.mapping.TENSOR_TYPE_TO_NP_TYPE
    )

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

quant_setting = QuantizationSettingFactory.espdl_setting()
quant_setting.tqt_optimization = True
if quant_setting.tqt_optimization:
    s = quant_setting.tqt_optimization_setting
    s.steps = {args.steps if args.steps != 300 else tqt_cfg.get("TQT_STEPS", args.steps)}
    s.lr = {args.lr if args.lr != 1e-6 else tqt_cfg.get("TQT_LR", args.lr)}
    s.collecting_device = "{args.device}"
    s.int_lambda = {tqt_cfg.get("TQT_INT_LAMBDA", 0.1)}
    s.block_size = {tqt_cfg.get("TQT_BLOCK_SIZE", 2)}
    s.gamma = 0.01
    s.is_scale_trainable = True
    s.is_weight_trainable = {args.tune_weights}

calib_np = np.load(r"{os.path.abspath(calib_npy_path)}")
calib_data = [torch.from_numpy(calib_np[i:i+1]) for i in range(calib_np.shape[0])]

print("[Worker] Starting espdl_quantize_onnx...")
graph = espdl_quantize_onnx(
    onnx_import_file=r"{os.path.abspath(onnx_path)}",
    espdl_export_file=r"{os.path.abspath(espdl_path)}",
    calib_dataloader=calib_data,
    calib_steps={n},
    input_shape=[1, {color_channels}, {input_height}, {input_width}],
    target="{target_backend}",
    num_of_bits={args.bits},
    setting=quant_setting,
    device="{args.device}"
)

from esp_ppq.api.interface import export_ppq_graph
from esp_ppq import TargetPlatform
quant_onnx_path = r"{os.path.abspath(espdl_path)}".replace(".espdl", "_quantized.onnx")
print(f"[Worker] Exporting Scale-Preserving ONNX -> {{quant_onnx_path}}")
export_ppq_graph(graph, platform=TargetPlatform.ONNXRUNTIME, graph_save_to=quant_onnx_path)
print("[Worker] ESP-DL Quantization finished successfully!")
'''
        with open(worker_script, 'w', encoding='utf-8') as f:
            f.write(worker_script_content)

        print("🔄 Spawning isolated TQT worker...")
        env = os.environ.copy()
        if args.device == "cpu": env["CUDA_VISIBLE_DEVICES"] = ""

        max_retries = 2
        for attempt in range(max_retries):
            try:
                subprocess.check_call([sys.executable, worker_script], env=env, timeout=300) # 5 min timeout
                break
            except subprocess.TimeoutExpired:
                print(f"⚠️ TQT worker timed out (attempt {attempt+1}/{max_retries})")
            except subprocess.CalledProcessError as e:
                print(f"⚠️ TQT worker failed (attempt {attempt+1}/{max_retries}): {e}")
                if e.stdout:
                    print(f"   Stdout:\n{e.stdout}")
                if e.stderr:
                    print(f"   Stderr:\n{e.stderr}")
                if attempt == max_retries - 1: raise
                time.sleep(2)
        
        if os.path.exists(calib_npy_path): os.remove(calib_npy_path)
        if os.path.exists(worker_script): os.remove(worker_script)

        if args.tflite:
            tflite_suite_export(onnx_path, calib_data, args, espdl_path)

    except Exception as e:
        print(f"❌ Quantization error: {e}")
        import traceback
        traceback.print_exc()

    if os.path.exists(espdl_path):
        print(f"✅ Export complete: {espdl_path}")
        if args.organize:
            organize_output_folder(os.path.dirname(espdl_path))
    else:
        print(f"❌ Export FAILED: {espdl_path} not found")
        sys.exit(1)

def has_quantized_div(tflite_model):
    """True if the model has a DIV that runs on integer tensors."""
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    dtypes = {t["index"]: t["dtype"] for t in interpreter.get_tensor_details()}
    return any(
        op["op_name"] == "DIV"
        and any(np.issubdtype(dtypes[i], np.integer) for i in op["inputs"] if i in dtypes)
        for op in interpreter._get_ops_details()
    )

def keep_div_in_float(converter, rep_gen, tflite_model):
    """Re-quantize a uint8 model with DIV left in float, if it contains a DIV.

    TFLite's int8 DIV raises "divide by zero" when the divisor is stored as raw 0,
    which is a non-zero real value whenever the zero point is not 0. v24 divides by
    each image's intensity range, so some ordinary images hit it.
    """
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    if not any(op["op_name"] == "DIV" for op in interpreter._get_ops_details()):
        return tflite_model

    from tensorflow.lite.python import convert as tflite_convert
    print("   🔧 DIV found: keeping it in float")
    debugger = tf.lite.experimental.QuantizationDebugger(
        converter=converter,
        debug_dataset=rep_gen,
        debug_options=tf.lite.experimental.QuantizationDebugOptions(denylisted_ops=["DIV"]),
    )
    # debugger.get_nondebug_quantized_model() would give float input/output
    return tflite_convert.mlir_quantize(
        debugger.calibrated_model,
        fully_quantize=False,
        input_data_type=tf.uint8,
        output_data_type=tf.uint8,
        denylisted_ops=["DIV"],
    )

def tflite_suite_export(onnx_path, calib_data, args, espdl_path):
    """Generates the full suite of TFLite variants.
    
    All variants are generated from the original FP32 ONNX.
    onnx2tf performs its own full-integer quantization from the FP32 model;
    using the TQT-quantized ONNX (with Q/DQ nodes) as input breaks
    the conversion and produces un-quantized (float32-size) output.
    """
    output_dir = os.path.dirname(espdl_path)
    # Normalize: if espdl is under full_models/, output to the export root
    output_dir = export_root_of(output_dir)
    model_base_name = os.path.basename(espdl_path).replace(".espdl", "")
    
    # Detect TQT-quantized ONNX (produced by the TQT worker)
    quantized_onnx_path = os.path.join(output_dir, f"{model_base_name}_quantized.onnx")
    has_tqt_onnx = os.path.exists(quantized_onnx_path)
    if has_tqt_onnx:
        print(f"   🔍 Found TQT-quantized ONNX: {os.path.basename(quantized_onnx_path)}")
    
    # Disable XNNPACK delegate for TFLite Micro compatibility
    # onnx2tf doesn't expose the converter API, so we use the env var approach
    if getattr(params, 'DISABLE_XNNPACK', True):
        os.environ["TF_ENABLE_XNNPACK"] = "0"
        print("   🔧 XNNPACK delegate disabled for TFLite Micro compatibility")
    
    # Number of calibration samples — more samples = better quantization range coverage
    n_calib = min(len(calib_data), 500)
    
    calib_npy_path = os.path.join(output_dir, "onnx2tf_calib_temp.npy")
    onnx2tf_calib = []
    for i in range(n_calib):
        sample = calib_data[i].numpy().transpose(0, 2, 3, 1) # NCHW -> NHWC
        onnx2tf_calib.append(sample)
    np.save(calib_npy_path, np.concatenate(onnx2tf_calib, axis=0))
    
    # Only produce float32 (PC benchmark). float16, dynamic_range, int16_act
    # have no production use on ESP32 and are removed from the pipeline.
    # Retained as comments for reference:
    #   ("_float16",            {"output_float16_quantized_tflite": True}),
    #   ("_dynamic_range_quant", {"output_dynamic_range_quantized_tflite": True}),
    #   ("_integer_quant_with_int16_act", {"output_integer_quantized_tflite": True, "quant_spec": {"quant_spec_conv_activation": "int16"}}),
    variants = [
        ("_float32",            {"output_integer_quantized_tflite": False}),
    ]
    
    print(f"📦 Generating TFLite variant suite for {args.target} in {output_dir}...")

    # ── Step 1: Run integer_quant_float32 variant FIRST ────────────────
    # This creates saved_model/ which we need for the uint8 I/O variant.
    int_quant_target = os.path.join(output_dir, f"{model_base_name}_quantized_integer_quant_float32.tflite")
    print(f"   🚀 Exporting: {os.path.basename(int_quant_target)}")
    try:
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=output_dir,
            custom_input_op_name_np_data_path=[["input", calib_npy_path, [0,0,0], [1,1,1]]],
            not_use_onnxsim=True,
            non_verbose=True,
            overwrite_input_shape=["input", 1, params.INPUT_CHANNELS, params.INPUT_HEIGHT, params.INPUT_WIDTH],
            output_integer_quantized_tflite=True,
        )
        patterns = ["model_integer_only.tflite", "model.tflite"]
        found = False
        for p in patterns:
            src = os.path.join(output_dir, p)
            if os.path.exists(src):
                if os.path.abspath(src) != os.path.abspath(int_quant_target):
                    shutil.move(src, int_quant_target)
                found = True; break
        if not found:
            # Scan only the top-level directory; never reach into full_models/
            for f in os.listdir(output_dir):
                if not f.endswith(".tflite"):
                    continue
                src = os.path.join(output_dir, f)
                if os.path.isfile(src) and all(x not in f for x in ["quantized", "espdl"]):
                    shutil.move(src, int_quant_target)
                    found = True; break
        if found:
            print(f"   ✅ Saved: {os.path.basename(int_quant_target)}")
    except Exception as e:
        print(f"   ⚠️ _integer_quant_float32 failed: {e}")

    # ── Step 2: Generate uint8 I/O variant from saved_model ────────────
    # onnx2tf may output saved_model/ dir OR saved_model.pb + variables/ at root.
    saved_model_dir = os.path.join(output_dir, "saved_model")
    if not os.path.exists(saved_model_dir):
        # Check for root-level saved_model.pb + variables/
        if os.path.exists(os.path.join(output_dir, "saved_model.pb")) and \
           os.path.exists(os.path.join(output_dir, "variables")):
            saved_model_dir = output_dir
    if os.path.exists(saved_model_dir) and len(onnx2tf_calib) > 0:
        # Strip chip suffix for the uint8 filename (shared across all chip targets)
        uint8_base = model_base_name
        for chip in ("_esp32", "_esp32s3", "_esp32p4"):
            if uint8_base.endswith(chip):
                uint8_base = uint8_base[: -len(chip)]
                break
        uint8_target = os.path.join(output_dir, f"{uint8_base}_quantized_integer_quant_uint8.tflite")
        # An export made before DIV was kept in float must be rebuilt
        stale = os.path.exists(uint8_target) and has_quantized_div(Path(uint8_target).read_bytes())
        if stale:
            print(f"   ♻️  Rebuilding (quantized DIV): {os.path.basename(uint8_target)}")
        if stale or not os.path.exists(uint8_target):
            print(f"   🚀 Exporting: {os.path.basename(uint8_target)} (uint8 I/O)")
            try:
                converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                def rep_gen():
                    for sample in onnx2tf_calib:
                        yield [sample]
                converter.representative_dataset = rep_gen
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
                converter.inference_input_type = tf.uint8
                converter.inference_output_type = tf.uint8
                converter.experimental_new_quantizer = True
                uint8_tflite = converter.convert()
                uint8_tflite = keep_div_in_float(converter, rep_gen, uint8_tflite)
                with open(uint8_target, "wb") as f:
                    f.write(uint8_tflite)
                print(f"   ✅ Saved: {os.path.basename(uint8_target)} ({len(uint8_tflite)/1024:.1f} KB)")
            except Exception as e:
                print(f"   ⚠️ UINT8 variant failed: {e}")
        else:
            print(f"   ⏭️  Already exists: {os.path.basename(uint8_target)}")

    # ── Step 3: Run remaining variants ────────────────────────────────
    # saved_model/ may be overwritten by these calls, but uint8 is done.
    for suffix, flags in variants:
        target_path = os.path.join(output_dir, f"{model_base_name}_quantized{suffix}.tflite")
        print(f"   🚀 Exporting: {os.path.basename(target_path)}")
        try:
            onnx2tf.convert(
                input_onnx_file_path=onnx_path,
                output_folder_path=output_dir,
                custom_input_op_name_np_data_path=[["input", calib_npy_path, [0,0,0], [1,1,1]]],
                not_use_onnxsim=True,
                non_verbose=True,
                overwrite_input_shape=["input", 1, params.INPUT_CHANNELS, params.INPUT_HEIGHT, params.INPUT_WIDTH],
                **flags
            )
            patterns = ["model_integer_only.tflite", "model.tflite"]
            found = False
            for p in patterns:
                src = os.path.join(output_dir, p)
                if os.path.exists(src):
                    if os.path.abspath(src) != os.path.abspath(target_path):
                        shutil.move(src, target_path)
                    found = True; break
            if not found:
                # Scan only the top-level directory; never reach into full_models/
                for f in os.listdir(output_dir):
                    if not f.endswith(".tflite"):
                        continue
                    src = os.path.join(output_dir, f)
                    if os.path.isfile(src) and all(x not in f for x in ["quantized", "espdl"]):
                        shutil.move(src, target_path)
                        found = True; break
            if found: print(f"   ✅ Saved: {os.path.basename(target_path)}")
        except Exception as e:
            print(f"   ⚠️ Variant {suffix} failed: {e}")

    if os.path.exists(calib_npy_path): os.remove(calib_npy_path)
    for folder in ["saved_model", "tf_layers"]:
        p = os.path.join(output_dir, folder)
        if os.path.exists(p): shutil.rmtree(p)

def export_root_of(directory):
    """Return the export folder for a folder that may be under full_models/."""
    if os.path.basename(directory) == "full_models":
        return os.path.dirname(directory)
    parent = os.path.dirname(directory)
    if os.path.basename(parent) == "full_models":
        return os.path.dirname(parent)
    return directory

def model_folder(filename):
    """Name of the full_models/ sub-folder for a model file, or None."""
    chip = re.search(r"_(esp32(?:s3|p4)?)[._]", filename)
    if chip and filename.endswith((".espdl", ".tflite", ".onnx", ".info", ".json")):
        return chip.group(1)
    if filename.endswith("_integer_quant_uint8.tflite"):
        return "tflite_micro"
    if filename.endswith("_float32.tflite") and "_integer_quant" not in filename:
        return "pc"
    return None

def sort_full_models(output_dir):
    """Group the models into one full_models/ sub-folder per target.

    Files at the root are copied, so the tools that read them there still work.
    Files lying directly in full_models/ are moved.
    """
    full_models_dir = os.path.join(output_dir, "full_models")

    def place(source_dir, filename, folder, transfer):
        target_dir = os.path.join(full_models_dir, folder)
        os.makedirs(target_dir, exist_ok=True)
        transfer(os.path.join(source_dir, filename), os.path.join(target_dir, filename))

    for f in sorted(os.listdir(output_dir)):
        if os.path.isfile(os.path.join(output_dir, f)) and model_folder(f):
            place(output_dir, f, model_folder(f), shutil.copy2)

    for f in sorted(os.listdir(full_models_dir)):
        if os.path.isfile(os.path.join(full_models_dir, f)) and not f.startswith("."):
            place(full_models_dir, f, model_folder(f) or "other", os.replace)

def organize_output_folder(output_dir):
    """Clean root directory keeping ONLY production-essential artifacts.
    
    Two-pass operation:
    
    Pass 1 (pull) — Scan full_models/ and pull root-level artifacts back to root:
      - *integer_quant_uint8.tflite  (ESP32 TFLite Micro — uint8 I/O)
      - *float32.tflite             (PC benchmarking — float32)
      - Clean up onnx2tf intermediates (fingerprint.pb, saved_model.pb, variables/, assets/)
    
    Pass 2 (push) — Scan root directory, move remaining .tflite/.espdl to full_models/:
      - .espdl (ESP-DL SDK binaries — not needed at root)
      - *integer_quant_float32.tflite (intermediate, kept for reference)
      - Any other .tflite (legacy names, never produced by current pipeline)
    
    Keeps at root after both passes:
      - *integer_quant_uint8.tflite
      - *float32.tflite
      - .keras, .onnx

    Pass 3 (sort) — see sort_full_models().
    """
    full_models_dir = os.path.join(output_dir, "full_models")
    if not os.path.exists(full_models_dir):
        os.makedirs(full_models_dir)
    print(f"Organizing: {output_dir}")

    # ── Pass 1: Pull root-level artifacts back from full_models/ ──────────
    for f in sorted(os.listdir(full_models_dir)):
        src = os.path.join(full_models_dir, f)
        if os.path.isdir(src) or f.startswith('.'):
            continue

        # Pull production files back to root (never pull intermediate _integer_quant_float32)
        if f.endswith("_integer_quant_uint8.tflite") or \
           (f.endswith("_float32.tflite") and "_integer_quant_float32" not in f):
            dst = os.path.join(output_dir, f)
            if os.path.exists(dst):
                os.remove(dst)
            try:
                shutil.move(src, dst)
                print(f"   ⬆ Pulled back: {f}")
            except Exception as e:
                print(f"   Warning: could not pull {f}: {e}")
            continue

    # Clean garbage from full_models/
    # — onnx2tf intermediates
    for entry in ["fingerprint.pb", "saved_model.pb"]:
        p = os.path.join(full_models_dir, entry)
        if os.path.isfile(p):
            os.remove(p)
            print(f"   🗑️ Deleted: {entry}")
    for entry in ["variables", "assets"]:
        p = os.path.join(full_models_dir, entry)
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
            print(f"   🗑️ Deleted dir: {entry}")
    # — legacy .tflite variants no longer produced by the pipeline
    for f in sorted(os.listdir(full_models_dir)):
        if not f.endswith(".tflite"):
            continue
        # These naming patterns were from old pipeline runs and are never regenerated
        if ("_full_integer_quant" in f or
            "_integer_quant_with_int16" in f or
            f.endswith("_integer_quant.tflite")):
            try:
                os.remove(os.path.join(full_models_dir, f))
                print(f"   🗑️ Deleted legacy: {f}")
            except Exception as e:
                print(f"   Warning: could not delete legacy {f}: {e}")

    # ── Pass 2: Push non-essential files from root to full_models/ ────────
    for f in sorted(os.listdir(output_dir)):
        src = os.path.join(output_dir, f)
        if os.path.isdir(src) or f.startswith('.'):
            continue

        # Keep these at root:
        #   *_integer_quant_uint8.tflite  — ESP32 deploy target
        #   *_quantized_float32.tflite    — PC benchmark (from Step 3)
        #   *_integer_quant_float32.tflite is an intermediate — push to full_models/
        if (f.endswith("_integer_quant_uint8.tflite") or
            (f.endswith("_float32.tflite") and "_integer_quant_float32" not in f) or
            f.endswith(".keras") or f.endswith(".onnx")):
            continue

        # Delete known onnx2tf intermediates found at root
        if f in ("fingerprint.pb", "saved_model.pb"):
            try:
                os.remove(src)
                print(f"   🗑️ Deleted: {f}")
            except Exception as e:
                print(f"   Warning: could not delete {f}: {e}")
            continue

        # Push everything else
        if f.endswith(".tflite") or f.endswith(".espdl"):
            dst = os.path.join(full_models_dir, f)
            if os.path.exists(dst):
                os.remove(dst)
            try:
                shutil.move(src, dst)
            except Exception as e:
                print(f"   Warning: could not move {f}: {e}")

    # ── Pass 3: One sub-folder per target in full_models/ ─────────────────
    sort_full_models(output_dir)

if __name__ == "__main__":
    validate_full_config()
    main()
