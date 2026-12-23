"""
digit_recognizer_v46 – universal inverted bottlenecks with a position-aware head (IoT)
"""

import tensorflow as tf

import config as params

STEM = 16
# (kind, output channels, expansion, depthwise kernel, stride)
BLOCKS = [('fused', 24, 2, 3, 2), ('uib', 24, 3, 3, 1),
          ('uib', 40, 4, 5, 2), ('uib', 40, 3, 5, 1), ('uib', 40, 3, 3, 1)]
HEAD = 96


def _conv_bn(x, filters, kernel, name, stride=1, activation=True):
    x = tf.keras.layers.Conv2D(filters, kernel, strides=stride, padding='same', use_bias=False,
                               kernel_initializer='he_normal', name=f'{name}_conv')(x)
    x = tf.keras.layers.BatchNormalization(name=f'{name}_bn')(x)
    return tf.keras.layers.ReLU(max_value=6.0, name=f'{name}_relu6')(x) if activation else x


def _depthwise_bn(x, kernel, name, stride=1, padding='same'):
    x = tf.keras.layers.DepthwiseConv2D(kernel, strides=stride, padding=padding, use_bias=False,
                                        depthwise_initializer='he_normal', name=name)(x)
    x = tf.keras.layers.BatchNormalization(name=f'{name}_bn')(x)
    return tf.keras.layers.ReLU(max_value=6.0, name=f'{name}_relu6')(x)


def _block(x, kind, filters, expansion, kernel, stride, name):
    shortcut = x
    wide = x.shape[-1] * expansion
    if kind == 'fused':
        y = _conv_bn(x, wide, kernel, f'{name}_fused', stride)
    else:
        y = _conv_bn(x, wide, 1, f'{name}_expand')
        y = _depthwise_bn(y, kernel, f'{name}_dw', stride)
    y = _conv_bn(y, filters, 1, f'{name}_project', activation=False)
    if stride == 1 and shortcut.shape[-1] == filters:
        y = tf.keras.layers.Add(name=f'{name}_add')([shortcut, y])
    return y


def create_digit_recognizer_v46():
    inputs = tf.keras.Input(shape=params.INPUT_SHAPE, name='input')
    x = _conv_bn(inputs, STEM, 3, 'stem')
    for i, (kind, filters, expansion, kernel, stride) in enumerate(BLOCKS, 1):
        x = _block(x, kind, filters, expansion, kernel, stride, f'b{i}')
    x = _conv_bn(x, HEAD, 1, 'head')
    # One weight per position instead of average pooling: where the digit sits matters
    x = _depthwise_bn(x, (x.shape[1], x.shape[2]), 'gdconv', padding='valid')
    x = tf.keras.layers.Flatten(name='flatten')(x)
    x = tf.keras.layers.Dropout(0.2, name='dropout')(x)
    activation = None if params.USE_LOGITS else 'softmax'
    outputs = tf.keras.layers.Dense(params.NB_CLASSES, activation=activation,
                                    name='logits' if params.USE_LOGITS else 'output')(x)
    return tf.keras.Model(inputs, outputs, name='digit_recognizer_v46')
