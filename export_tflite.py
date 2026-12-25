"""
Export TFLite from a .keras model (supports any architecture).

Usage:
    python export_tflite.py --keras path/to/model.keras --model v16 --classes 100 --color rgb
    python export_tflite.py --keras path/to/model.keras --model v33_super_student_10 --classes 10 --color rgb --dry-run
"""
import argparse
import io
import os
import sys
import tempfile
import traceback

import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("DIGIT_NB_CLASSES", "10")
os.environ.setdefault("DIGIT_INPUT_CHANNELS", "3")

from utils import get_data_splits
from utils.preprocess import preprocess_for_training
from utils.tflite_converter import Float16Strategy, FullIntegerStrategy, build_representative_dataset
from utils.distiller import Distiller, MixedInputDistiller, ProgressiveDistiller, DistillationProgressCallback
from utils.ensemble_teacher import EnsembleTeacher
from models.convnext_blocks import DropPath

import zipfile
import json
import h5py

from models.model_factory import create_model_by_name
from models.digit_recognizer_v38 import RepVGGBlock, RepVGGModel
from models.digit_recognizer_v40 import AdaptiveBinarization, _ClipConstraint
from models.digit_recognizer_v45 import ContrastStretch

CUSTOM_OBJECTS = {
    "DropPath": DropPath,
    "Distiller": Distiller,
    "MixedInputDistiller": MixedInputDistiller,
    "ProgressiveDistiller": ProgressiveDistiller,
    "DistillationProgressCallback": DistillationProgressCallback,
    "EnsembleTeacher": EnsembleTeacher,
    "RepVGGBlock": RepVGGBlock,
    "RepVGGModel": RepVGGModel,
    "_ClipConstraint": _ClipConstraint,
    "AdaptiveBinarization": AdaptiveBinarization,
    "ContrastStretch": ContrastStretch,
}


def is_distiller_wrapper(keras_path: str) -> bool:
    """Check if the .keras file is a Distiller/ProgressiveDistiller wrapper."""
    with zipfile.ZipFile(keras_path) as z:
        cfg = json.loads(z.read("config.json"))
    class_name = cfg.get("class_name", "")
    return "istiller" in class_name


def load_model_safe(keras_path: str, model_name: str, classes: int, color: str) -> tf.keras.Model:
    """The trained model in a .keras file: a plain model, or a distiller's student.

    Raises if the weights cannot all be loaded; never returns an untrained model.
    """
    if not is_distiller_wrapper(keras_path):
        return tf.keras.models.load_model(keras_path, custom_objects=CUSTOM_OBJECTS, compile=False)
    if not model_name:
        raise ValueError("A distiller file needs --model: the architecture of its student")

    # Keras cannot rebuild a distiller (its config holds neither model), so build the
    # student and let Keras load its part of the file. It is the first model the
    # distiller holds, saved as layers/functional.
    import config as params
    input_shape = (params.INPUT_HEIGHT, params.INPUT_WIDTH, 3 if color == "rgb" else 1)
    student = create_model_by_name(model_name, num_classes=classes, input_shape=input_shape)
    with zipfile.ZipFile(keras_path) as z:
        weights = io.BytesIO(z.read("model.weights.h5"))
    with tempfile.TemporaryDirectory() as tmp:
        student_file = os.path.join(tmp, "student.weights.h5")
        with h5py.File(weights, "r") as source, h5py.File(student_file, "w") as target:
            group = source["layers/functional"]
            for name in group:
                group.copy(name, target)
        student.load_weights(student_file)  # raises on any missing or mismatched weight
    return student


def main():
    parser = argparse.ArgumentParser(description="Export TFLite from a .keras model")
    parser.add_argument("--keras", required=True, help="Path to .keras file")
    parser.add_argument("--model", default=None, help="Model name for filenames (inferred from filename if not set)")
    parser.add_argument("--classes", type=int, default=100, choices=[10, 100], help="Number of classes")
    parser.add_argument("--color", default="rgb", choices=["gray", "rgb"], help="Color mode")
    parser.add_argument("--dry-run", action="store_true", help="Only load model, don't export")
    args = parser.parse_args()

    os.environ["DIGIT_NB_CLASSES"] = str(args.classes)
    os.environ["DIGIT_INPUT_CHANNELS"] = "3" if args.color == "rgb" else "1"

    import config as params

    keras_path = os.path.abspath(args.keras)
    if not os.path.isfile(keras_path):
        print(f"❌ File not found: {keras_path}")
        sys.exit(1)

    output_dir = os.path.dirname(keras_path)
    model_name = args.model or os.path.splitext(os.path.basename(keras_path))[0]
    model_name = model_name.replace("best_model", "model").replace(" ", "_")

    print(f"📦 Loading {keras_path}...")
    m = load_model_safe(keras_path, args.model, args.classes, args.color)
    print(f"   ✅ Loaded {m.name} ({m.count_params():,} params)")

    from models._reparam import deploy_model
    m = deploy_model(m)

    if args.dry_run:
        print("\n🏁 DRY RUN — stopping. Remove --dry-run to export.")
        return

    # ── Float32 ──────────────────────────────────────────────────────────
    print(f"\n⏳ Float32 TFLite...")
    try:
        c = tf.lite.TFLiteConverter.from_keras_model(m)
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        f32 = c.convert()
        path = os.path.join(output_dir, f"{model_name}_float32.tflite")
        open(path, "wb").write(f32)
        print(f"   ✅ {model_name}_float32.tflite ({len(f32)/1024:.1f} KB)")
    except Exception as e:
        print(f"   ❌ Float32 failed: {e}")

    # ── Float16 ──────────────────────────────────────────────────────────
    print(f"⏳ Float16 TFLite...")
    try:
        f16 = Float16Strategy().convert(m)
        path = os.path.join(output_dir, f"{model_name}_float16.tflite")
        open(path, "wb").write(f16)
        print(f"   ✅ {model_name}_float16.tflite ({len(f16)/1024:.1f} KB)")
    except Exception as e:
        print(f"   ❌ Float16 failed: {e}")

    # ── Int8 ─────────────────────────────────────────────────────────────
    print(f"⏳ Int8 TFLite (calibration may take a moment)...")
    try:
        (x_train, _), _, _ = get_data_splits()
        n = min(200, len(x_train))
        x = preprocess_for_training(x_train[:n]).astype("float32")
        # x is already preprocessed: the default preprocess_fn would shift it a second time
        rep_ds = build_representative_dataset(x, n, preprocess_fn=lambda v: v)
        int8 = FullIntegerStrategy(representative_dataset=rep_ds).convert(m)
        path = os.path.join(output_dir, f"{model_name}_full_integer_quant.tflite")
        open(path, "wb").write(int8)
        print(f"   ✅ {model_name}_full_integer_quant.tflite ({len(int8)/1024:.1f} KB)")
    except Exception as e:
        print(f"   ❌ Int8 failed: {e}")
        traceback.print_exc()

    print(f"\n🎉 TFLite files saved to: {output_dir}")


if __name__ == "__main__":
    main()