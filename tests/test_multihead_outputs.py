"""Regression tests: v41/v42 output heads must be found whatever their list order."""

import random

import numpy as np
import pytest

from benchmark import predictor


class FakeInterpreter:
    """Just enough of a TFLite interpreter for TFLiteDigitPredictor.load_model.

    Keras position N is stored at tensor index 100 + N.
    """

    def __init__(self, names, signature=None):
        self._outputs = [
            {'name': name, 'index': 100 + pos, 'shape': np.array([1, 10]),
             'dtype': np.float32, 'quantization': (0.0, 0)}
            for pos, name in names
        ]
        self._signature = signature

    def get_input_details(self):
        return [{'shape': np.array([1, 32, 20, 3]), 'dtype': np.float32, 'index': 0}]

    def get_output_details(self):
        return self._outputs

    def get_signature_list(self):
        return {'serving_default': {}} if self._signature else {}

    def get_signature_runner(self, key):
        details = self._signature

        class Runner:
            def get_output_details(self):
                return details

        return Runner()


def shuffled(items):
    items = list(items)
    random.Random(0).shuffle(items)
    # Make sure the list order really differs from the Keras order
    return items if items[0][0] != 0 else items[::-1]


def signature_model(count):
    """PartitionedCall:K is the alphabetical rank of output_N, not N itself."""
    ranked = sorted(range(count), key=str)
    names = [(pos, f'PartitionedCall:{rank}') for rank, pos in enumerate(ranked)]
    signature = {f'output_{pos}': {'index': 100 + pos} for pos in range(count)}
    return FakeInterpreter(shuffled(names), signature)


def identity_model(count):
    names = [(pos, 'Identity' if pos == 0 else f'Identity_{pos}') for pos in range(count)]
    return FakeInterpreter(shuffled(names))


def load(monkeypatch, interpreter, version):
    monkeypatch.setattr(predictor, 'create_tflite_interpreter', lambda path: interpreter)
    return predictor.TFLiteDigitPredictor(f'digit_recognizer_{version}.tflite')


@pytest.mark.parametrize('build', [signature_model, identity_model])
def test_two_heads(monkeypatch, build):
    model = load(monkeypatch, build(2), 'v41')
    assert (model.idx_int, model.idx_dec) == (100, 101)


@pytest.mark.parametrize('build', [signature_model, identity_model])
def test_v42_twelve_outputs(monkeypatch, build):
    model = load(monkeypatch, build(12), 'v42')
    assert model.idx_int == 100
    # Keras order: integer, decimal marginal, then decimal_head_0..9
    assert model.idx_dec_heads == list(range(102, 112))


def test_unknown_names_are_rejected(monkeypatch):
    interpreter = FakeInterpreter([(0, 'PartitionedCall:0'), (1, 'PartitionedCall:1')])
    with pytest.raises(ValueError, match='Cannot tell which'):
        load(monkeypatch, interpreter, 'v41')
