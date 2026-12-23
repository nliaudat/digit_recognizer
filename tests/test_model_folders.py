import pytest

from quantize_espdl import export_root_of, organize_output_folder

ROOT_FILES = [
    "m.onnx", "best_model.keras", "training_config.json",
    "m_float32.tflite", "m_quantized_integer_quant_uint8.tflite",
]


def _export(tmp_path, chips=("esp32", "esp32s3")):
    """Leave the run folder as the pipeline does: organized after every chip."""
    for name in ROOT_FILES:
        (tmp_path / name).write_text(name)
    for chip in chips:
        for suffix in (".espdl", ".info", ".json", "_quantized.onnx",
                       "_quantized_float32.tflite", "_quantized_integer_quant_float32.tflite"):
            (tmp_path / f"m_{chip}{suffix}").write_text(chip)
        (tmp_path / "m_float16.tflite").write_text("other")
        organize_output_folder(str(tmp_path))


def _names(folder):
    return sorted(p.name for p in folder.iterdir())


def test_each_target_gets_its_own_folder(tmp_path):
    _export(tmp_path)
    full = tmp_path / "full_models"

    assert _names(full) == ["esp32", "esp32s3", "other", "pc", "tflite_micro"]
    assert _names(full / "tflite_micro") == ["m_quantized_integer_quant_uint8.tflite"]
    assert _names(full / "pc") == ["m_float32.tflite"]
    assert _names(full / "other") == ["m_float16.tflite"]
    assert _names(full / "esp32") == sorted(
        "m_esp32" + s for s in (".espdl", ".info", ".json", "_quantized.onnx",
                                "_quantized_float32.tflite", "_quantized_integer_quant_float32.tflite"))
    # The files other tools read are still at the root
    assert all((tmp_path / name).exists() for name in ROOT_FILES)


def test_regeneration_finds_espdl_in_the_chip_folders(tmp_path):
    # The script is git-ignored, so a fresh clone does not have it
    regenerate = pytest.importorskip("regenerate_TQT_tflite_output")
    _export(tmp_path)
    chip_folder = tmp_path / "full_models" / "esp32"

    assert export_root_of(str(chip_folder)) == str(tmp_path)
    assert regenerate.find_export_directories(str(tmp_path)) == [str(tmp_path)]
    assert regenerate.find_export_directories(str(tmp_path), recursive=True) == [str(tmp_path)]
    assert len(regenerate.get_espdl_pairs(str(tmp_path))) == 2
