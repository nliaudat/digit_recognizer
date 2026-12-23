#!/usr/bin/env python3
"""
train_best.py – train one model on the grouped split and measure it on held-out originals.

Every model gets the same data, augmentation and schedule, so results compare fairly.
Writes exported_models/<n>cls_RGB/<model>_<n>cls_RGB_PTQ_LOGITS_<tag>/ with the Keras
model, a float32 TFLite file, (unless --no-uint8) a uint8 TFLite file and metrics.json.

    python train_best.py --model digit_recognizer_v43 --classes 10
"""
import argparse
import json
import math
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
parser.add_argument('--classes', type=int, choices=[10, 100], required=True)
parser.add_argument('--epochs', type=int, default=80)
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--lr', type=float, default=3e-3)
parser.add_argument('--soft-labels', type=float, default=0.0,
                    help='sigma in classes of circular Gaussian targets (0 = hard labels)')
parser.add_argument('--no-uint8', action='store_true', help='PC-only model: skip quantization')
parser.add_argument('--tag', default=time.strftime('%m%d_%H%M'))
args = parser.parse_args()

# config reads these at import time
os.environ['DIGIT_NB_CLASSES'] = str(args.classes)
os.environ['DIGIT_INPUT_CHANNELS'] = '3'

import numpy as np
import tensorflow as tf

for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)

import config as params
from models.model_factory import create_model_by_name
from utils.multi_source_loader import get_data_splits

params.USE_LOGITS = True
tf.keras.utils.set_random_seed(params.SHUFFLE_SEED)
N = args.classes

(x_train, y_train), (x_val, y_val), (x_test, y_test) = get_data_splits()


def targets(y):
    if args.soft_labels <= 0:
        return tf.one_hot(y, N)
    d = tf.abs(tf.cast(tf.range(N), tf.float32) - tf.cast(y[:, None], tf.float32))
    d = tf.minimum(d, N - d)  # the wheel is circular: 9.9 is next to 0.0
    t = tf.exp(-0.5 * tf.square(d / args.soft_labels))
    return t / tf.reduce_sum(t, axis=1, keepdims=True)


def augment(x, y):
    """Mild geometry and light changes. Vertical shift stays tiny: it carries the value."""
    n = tf.shape(x)[0]
    h, w = float(params.INPUT_HEIGHT), float(params.INPUT_WIDTH)
    angle = tf.random.uniform([n], -4.0, 4.0) * math.pi / 180.0
    scale = tf.random.uniform([n], 0.92, 1.08)
    tx = tf.random.uniform([n], -1.5, 1.5)
    ty = tf.random.uniform([n], -0.7, 0.7)
    cos, sin = tf.cos(angle) * scale, tf.sin(angle) * scale
    cx, cy, zero = (w - 1) / 2, (h - 1) / 2, tf.zeros([n])
    transforms = tf.stack([cos, -sin, cx - cos * cx + sin * cy + tx,
                           sin, cos, cy - sin * cx - cos * cy + ty, zero, zero], axis=1)
    x = tf.raw_ops.ImageProjectiveTransformV3(
        images=x, transforms=transforms, output_shape=tf.shape(x)[1:3], fill_value=0.0,
        interpolation='BILINEAR', fill_mode='NEAREST')
    mean = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    x = (x - mean) * tf.random.uniform([n, 1, 1, 1], 0.7, 1.3) + mean
    x = x + tf.random.uniform([n, 1, 1, 1], -0.12, 0.12)
    x = x + tf.random.normal(tf.shape(x), stddev=0.015)
    return tf.clip_by_value(x, 0.0, 1.0), y


def to_float(x, y):
    return tf.cast(x, tf.float32) / 255.0, targets(y)


with tf.device('/cpu:0'):
    train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                .shuffle(len(x_train), reshuffle_each_iteration=True)
                .batch(args.batch, drop_remainder=True)
                .map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
                .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(512).map(to_float)

model = create_model_by_name(args.model, num_classes=N, input_shape=params.INPUT_SHAPE)

steps = len(x_train) // args.batch
schedule = tf.keras.optimizers.schedules.CosineDecay(
    args.lr / 25, decay_steps=(args.epochs - 3) * steps, warmup_target=args.lr,
    warmup_steps=3 * steps, alpha=0.01)
model.compile(
    optimizer=tf.keras.optimizers.AdamW(schedule, weight_decay=0.02, use_ema=True, ema_momentum=0.998),
    loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.02),
    metrics=['accuracy'])

out = f'exported_models/{N}cls_RGB/{args.model}_{N}cls_RGB_PTQ_LOGITS_{args.tag}'
os.makedirs(out, exist_ok=True)
best_path = f'{out}/best_model.keras'
model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2, callbacks=[
    tf.keras.callbacks.SwapEMAWeights(swap_on_epoch=True),
    tf.keras.callbacks.ModelCheckpoint(best_path, monitor='val_accuracy', save_best_only=True),
    tf.keras.callbacks.CSVLogger(f'{out}/training_log.csv'),
])
model = tf.keras.models.load_model(best_path, compile=False)


def scores(pred):
    d = np.abs(pred.astype(int) - y_test.astype(int))
    d = np.minimum(d, N - d)
    s = {'accuracy': float(np.mean(d == 0))}
    if N == 100:
        s['within_0.1'] = float(np.mean(d <= 1))
    return s


def tflite_scores(blob):
    interp = tf.lite.Interpreter(model_content=blob, num_threads=4)
    interp.allocate_tensors()
    inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]
    pred = np.empty(len(x_test), dtype=np.int64)
    for i, img in enumerate(x_test):
        sample = img[None] if inp['dtype'] == np.uint8 else img[None].astype(np.float32) / 255.0
        interp.set_tensor(inp['index'], sample)
        interp.invoke()
        pred[i] = np.argmax(interp.get_tensor(outp['index'])[0])
    return scores(pred), sorted({op['op_name'] for op in interp._get_ops_details()} - {'DELEGATE'})


logits = model.predict(x_test.astype(np.float32) / 255.0, batch_size=512, verbose=0)
metrics = {'model': args.model, 'classes': N, 'params': int(model.count_params()),
           'epochs': args.epochs, 'soft_labels': args.soft_labels,
           'train': len(x_train), 'val': len(x_val), 'test': len(x_test),
           'keras': scores(logits.argmax(1))}


@tf.function(input_signature=[tf.TensorSpec((1,) + tuple(params.INPUT_SHAPE), tf.float32)])
def serve(x):
    return model(x, training=False)


def converter():
    return tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model)


blob = converter().convert()
open(f'{out}/{args.model}_float32.tflite', 'wb').write(blob)
metrics['float32_kb'] = round(len(blob) / 1024, 1)

if not args.no_uint8:
    # calibrate on training images only
    calib = x_train[np.random.default_rng(0).choice(len(x_train), 2000, replace=False)]
    conv = converter()
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([c[None].astype(np.float32) / 255.0] for c in calib)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    blob = conv.convert()
    open(f'{out}/{args.model}_quantized_integer_quant_uint8.tflite', 'wb').write(blob)
    metrics['uint8_kb'] = round(len(blob) / 1024, 1)
    metrics['uint8'], metrics['uint8_ops'] = tflite_scores(blob)

with open(f'{out}/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print('RESULT', json.dumps(metrics))
