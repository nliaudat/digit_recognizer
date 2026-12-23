"""Keep DIV in float in quantized TFLite models. Shared by training and quantize_espdl.py."""
import numpy as np
import tensorflow as tf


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
    """Re-quantize a model with DIV left in float, if it contains a DIV.

    ``converter`` is the one that made ``tflite_model``; its input/output types are kept.

    TFLite's int8 DIV raises "divide by zero" when the divisor is stored as raw 0,
    which is a non-zero real value whenever the zero point is not 0. v24 divides by
    each image's intensity range, so some ordinary images hit it.
    """
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    if not any(op["op_name"] == "DIV" for op in interpreter._get_ops_details()):
        return tflite_model

    from tensorflow.lite.python import convert as tflite_convert
    print("   DIV found: keeping it in float")  # ASCII: stdout may be redirected as cp1252
    debugger = tf.lite.experimental.QuantizationDebugger(
        converter=converter,
        debug_dataset=rep_gen,
        debug_options=tf.lite.experimental.QuantizationDebugOptions(denylisted_ops=["DIV"]),
    )
    # debugger.get_nondebug_quantized_model() would give float input/output
    return tflite_convert.mlir_quantize(
        debugger.calibrated_model,
        fully_quantize=False,
        input_data_type=converter.inference_input_type,
        output_data_type=converter.inference_output_type,
        denylisted_ops=["DIV"],
    )
