"""
models/_reparam.py — structural re-parameterization
===================================================
A layer with several parallel branches trains better than a single convolution, and
because every branch is linear, the branches can be added up into that single
convolution afterwards. deploy_model() does so; the exporters call it, so the device
never sees the branches.

A layer takes part by having fused_weights() and to_deploy().
"""

import numpy as np
import tensorflow as tf


def _pad_before(size, kernel, stride):
    """Rows (or columns) that 'same' padding adds before the image."""
    out = -(-size // stride)
    return max((out - 1) * stride + kernel - size, 0) // 2


def fuse_branches(branches, kernel_size, stride, input_size):
    """Add (kernel, bias) branches of one 'same' convolution into a single one.

    With a stride of 2 and an even input, 'same' padding is not symmetric, so a small
    kernel does not always belong in the middle of the large one.
    """
    channels = branches[0][0].shape[2:]
    total = np.zeros((kernel_size, kernel_size, *channels), np.float32)
    total_bias = 0.0
    for kernel, bias in branches:
        k = kernel.shape[0]
        top, left = (_pad_before(n, kernel_size, stride) - _pad_before(n, k, stride) for n in input_size)
        total[top:top + k, left:left + k] += kernel
        total_bias = total_bias + bias
    return total, total_bias


def batchnorm_scale_bias(bn):
    """BatchNormalization at inference as (scale, bias) of a preceding convolution without bias."""
    gamma, beta, mean, variance = (np.asarray(w) for w in (bn.gamma, bn.beta, bn.moving_mean, bn.moving_variance))
    scale = gamma / np.sqrt(variance + bn.epsilon)
    return scale, beta - mean * scale


@tf.keras.utils.register_keras_serializable(package='digit_recognizer')
class RepDepthwiseConv2D(tf.keras.layers.Layer):
    """Depthwise convolution trained as k×k + 3×3 + 1×1 + identity, each with batch norm.

    Deployed, it is one DepthwiseConv2D with a bias. No activation.
    """

    def __init__(self, kernel_size=3, strides=1, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size, self.strides = kernel_size, strides
        self.sizes = sorted({kernel_size, 3, 1} - set(range(kernel_size + 1, 4)), reverse=True)
        self.convs = [tf.keras.layers.DepthwiseConv2D(k, strides=strides, padding='same', use_bias=False,
                                                      depthwise_initializer='he_normal', name=f'dw{k}')
                      for k in self.sizes]
        self.bns = [tf.keras.layers.BatchNormalization(name=f'bn{k}') for k in self.sizes]
        self.identity_bn = tf.keras.layers.BatchNormalization(name='bn_identity') if strides == 1 else None

    def build(self, input_shape):
        for conv, bn in zip(self.convs, self.bns):
            conv.build(input_shape)
            bn.build(conv.compute_output_shape(input_shape))
        if self.identity_bn is not None:
            self.identity_bn.build(input_shape)
        self.built = True

    def call(self, inputs, training=None):
        x = tf.add_n([bn(conv(inputs), training=training) for conv, bn in zip(self.convs, self.bns)])
        if self.identity_bn is not None:
            x += self.identity_bn(inputs, training=training)
        return x

    def compute_output_shape(self, input_shape):
        return self.convs[0].compute_output_shape(input_shape)

    def fused_weights(self):
        branches = []
        for conv, bn in zip(self.convs, self.bns):
            scale, bias = batchnorm_scale_bias(bn)
            branches.append((np.asarray(conv.kernel) * scale[None, None, :, None], bias))
        if self.identity_bn is not None:
            scale, bias = batchnorm_scale_bias(self.identity_bn)
            branches.append((scale[None, None, :, None], bias))
        return list(fuse_branches(branches, self.kernel_size, self.strides, self.input.shape[1:3]))

    def to_deploy(self):
        return tf.keras.layers.DepthwiseConv2D(self.kernel_size, strides=self.strides, padding='same', name=self.name)

    def get_config(self):
        return {**super().get_config(), 'kernel_size': self.kernel_size, 'strides': self.strides}


def deploy_model(model):
    """The model with every multi-branch layer fused; the same object if it has none."""
    if not any(hasattr(layer, 'to_deploy') for layer in getattr(model, 'layers', [])):
        return model

    def clone(layer):
        return layer.to_deploy() if hasattr(layer, 'to_deploy') else type(layer).from_config(layer.get_config())

    plain = tf.keras.Model(model.inputs, model.outputs, name=model.name)
    fused = tf.keras.models.clone_model(plain, clone_function=clone)
    for source, target in zip(plain.layers, fused.layers):
        target.set_weights(source.fused_weights() if hasattr(source, 'to_deploy') else source.get_weights())
    print(f"🔄 Fused the training branches of {model.name}: "
          f"{model.count_params():,} → {fused.count_params():,} parameters")
    return fused
