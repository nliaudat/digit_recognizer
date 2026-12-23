# models/digit_recognizer_v38.py
"""
digit_recognizer_v38 – RepVGG-style Reparameterizable IoT Model
================================================================
Design: Multi-branch training for richer gradients, which can be
mathematically folded into a single VGG-like conv block for inference.
Zero inference overhead while benefiting from complex training dynamics.

The exporters fold the branches with models/_reparam.py:deploy_model().
"""

import tensorflow as tf
import numpy as np
import config as params
from models._reparam import batchnorm_scale_bias, fuse_branches

try:
    import tensorflow_model_optimization as tfmot
    QAT_AVAILABLE = True
except ImportError:
    QAT_AVAILABLE = False


class RepVGGBlock(tf.keras.layers.Layer):
    """
    A RepVGG block.
    During training: uses parallel 3x3 conv, 1x1 conv, and identity branches.
    During inference (after reparameterization): uses a single 3x3 conv.
    """
    def __init__(self, in_channels, out_channels, stride=1, deploy=False, name_prefix='rep', **kwargs):
        super().__init__(**{'name': name_prefix, **kwargs})   # a saved config has a name too
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.deploy = deploy
        self.name_prefix = name_prefix

        if self.deploy:
            self.rbr_reparam = tf.keras.layers.Conv2D(
                filters=out_channels, kernel_size=3, strides=stride,
                padding='same', use_bias=True, name=f'{name_prefix}_reparam_conv'
            )
        else:
            self.rbr_dense = tf.keras.Sequential([
                tf.keras.layers.Conv2D(
                    filters=out_channels, kernel_size=3, strides=stride,
                    padding='same', use_bias=False, name=f'{name_prefix}_dense_conv'
                ),
                tf.keras.layers.BatchNormalization(name=f'{name_prefix}_dense_bn')
            ], name=f'{name_prefix}_dense_branch')

            self.rbr_1x1 = tf.keras.Sequential([
                tf.keras.layers.Conv2D(
                    filters=out_channels, kernel_size=1, strides=stride,
                    padding='same', use_bias=False, name=f'{name_prefix}_1x1_conv'
                ),
                tf.keras.layers.BatchNormalization(name=f'{name_prefix}_1x1_bn')
            ], name=f'{name_prefix}_1x1_branch')

            if out_channels == in_channels and stride == 1:
                self.rbr_identity = tf.keras.layers.BatchNormalization(name=f'{name_prefix}_id_bn')
            else:
                self.rbr_identity = None

        self.relu = tf.keras.layers.ReLU(max_value=6.0, name=f'{name_prefix}_relu6')

    def get_config(self):
        config = super().get_config()
        config.update({
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "stride": self.stride,
            "deploy": self.deploy,
            "name_prefix": self.name_prefix,
        })
        return config

    def call(self, inputs, training=None):
        if hasattr(self, 'rbr_reparam'):
            return self.relu(self.rbr_reparam(inputs))

        if self.rbr_identity is None:
            id_out = 0
        else:
            id_out = self.rbr_identity(inputs, training=training)

        return self.relu(self.rbr_dense(inputs, training=training) +
                         self.rbr_1x1(inputs, training=training) +
                         id_out)

    def fused_weights(self):
        """Kernel and bias of the single 3x3 convolution that equals the branches."""
        if self.deploy:
            return self.rbr_reparam.get_weights()
        branches = []
        for conv, bn in (self.rbr_dense.layers, self.rbr_1x1.layers):
            scale, bias = batchnorm_scale_bias(bn)
            branches.append((np.asarray(conv.kernel) * scale, bias))
        if self.rbr_identity is not None:
            scale, bias = batchnorm_scale_bias(self.rbr_identity)
            branches.append((np.diag(scale)[None, None], bias))
        return list(fuse_branches(branches, 3, self.stride, self.input.shape[1:3]))

    def to_deploy(self):
        return tf.keras.layers.Conv2D(self.out_channels, 3, strides=self.stride, padding='same',
                                      activation='relu6', name=self.name)


class RepVGGModel(tf.keras.Model):
    """Kept so that saved v38 models, which name this class, still load."""


def create_digit_recognizer_v38(num_classes=None, input_shape=None, deploy=False, **kwargs):
    """
    RepVGG-style IoT digit recognizer.
    """
    if num_classes is None:
        num_classes = params.NB_CLASSES
    if input_shape is None:
        input_shape = params.INPUT_SHAPE

    inputs = tf.keras.Input(shape=input_shape, name='input')

    # Keep channels small to stay under 100KB INT8 when fused
    # The actual FLOPs/params during training are ~3x higher
    
    # 32x20
    x = RepVGGBlock(input_shape[-1], 24, stride=1, deploy=deploy, name_prefix='rep_entry')(inputs)
    
    # 16x10
    x = RepVGGBlock(24, 32, stride=2, deploy=deploy, name_prefix='rep_s1_b1')(x)
    x = RepVGGBlock(32, 32, stride=1, deploy=deploy, name_prefix='rep_s1_b2')(x)
    
    # 8x5
    x = RepVGGBlock(32, 48, stride=2, deploy=deploy, name_prefix='rep_s2_b1')(x)
    x = RepVGGBlock(48, 48, stride=1, deploy=deploy, name_prefix='rep_s2_b2')(x)
    
    # Deeper
    x = RepVGGBlock(48, 64, stride=1, deploy=deploy, name_prefix='rep_s3_b1')(x)
    
    # Head expansion
    x = tf.keras.layers.Conv2D(
        96, (1, 1), padding='same',
        kernel_initializer='he_normal', use_bias=False,
        name='head_conv'
    )(x)
    x = tf.keras.layers.BatchNormalization(name='head_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='head_relu6')(x)

    x = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name='gap')(x)
    x = tf.keras.layers.Flatten(name='flatten')(x)

    if params.USE_LOGITS:
        outputs = tf.keras.layers.Dense(
            num_classes, activation=None, name='logits'
        )(x)
    else:
        outputs = tf.keras.layers.Dense(
            num_classes, activation='softmax', name='output'
        )(x)

    model = RepVGGModel(inputs, outputs, name='digit_recognizer_v38')
    return model


def create_qat_model(base_model=None):
    if base_model is None:
        base_model = create_digit_recognizer_v38()
    if not QAT_AVAILABLE:
        print("Warning: QAT not available. Returning base model.")
        return base_model
        
    print("WARNING: RepVGG models should be reparameterized BEFORE QAT.")
    print("If you are running QAT directly, ensure the model is in deploy mode.")
    try:
        with tfmot.quantization.keras.quantize_scope():
            qat_model = tfmot.quantization.keras.quantize_model(base_model)
        print("QAT model created for digit_recognizer_v38")
        return qat_model
    except Exception as e:
        print(f"QAT failed ({e}) – returning base model.")
        return base_model


if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    m = create_digit_recognizer_v38(deploy=False)
    m.summary()
    p_train = m.count_params()
    
    # Test reparameterization
    dummy = tf.random.uniform((1, 32, 20, 3))
    y_before = m(dummy, training=False)
    m.reparameterize()
    y_after = m(dummy, training=False)
    
    print("\nReparameterized Model Summary:")
    m.summary()
    p_deploy = m.count_params()
    
    diff = tf.reduce_max(tf.abs(y_before - y_after)).numpy()
    print(f"\nTraining parameters: {p_train:,}")
    print(f"Deploy parameters: {p_deploy:,}")
    print(f"Estimated INT8 KB (deploy): ~{p_deploy * 1.1 / 1024:.1f}")
    print(f"Max difference after reparam: {diff}")
    assert diff < 1e-4, "Reparameterization mismatch!"
    print("Reparameterization mathematical check passed.")
