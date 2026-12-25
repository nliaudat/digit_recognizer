"""Defaults of train.py: the recipe and the extra image sets for 10 classes, config/ alone for 100."""
import json
import os

import pytest

import config as params
import retrain_all
import train

NAMES = ("LOSS_TYPE", "USE_DYNAMIC_SCHEDULER", "LR_SCHEDULER_TYPE", "EPOCHS")
ONECYCLE = ("sparse_categorical_crossentropy", False, "onecycle", 60)
CONFIG = tuple(getattr(params, name) for name in NAMES)


@pytest.fixture
def settings_of(monkeypatch):
    """The settings that train.py trains with for these options."""
    kept = {k: v for k, v in vars(params).items() if k.isupper()}
    environment = dict(os.environ)

    def run(*options):
        for name, value in kept.items():
            setattr(params, name, value)
        seen = []

        def stop(*_, **__):
            seen.append(tuple(getattr(params, name) for name in NAMES))
            run.extra = [s["name"] for s in params.DATA_SOURCES if s in params.EXTRA_SOURCES]
            raise KeyboardInterrupt

        monkeypatch.setattr(train, "train_model", stop)
        monkeypatch.setattr(train.sys, "argv", ["train.py", "--color", "rgb", *options])
        with pytest.raises(KeyboardInterrupt):
            train.main()
        return seen[0]

    yield run
    for name, value in kept.items():
        setattr(params, name, value)
    os.environ.clear()
    os.environ.update(environment)
    params.update_derived_parameters()


def test_default_recipe_depends_on_the_classes(settings_of):
    assert CONFIG != ONECYCLE
    assert settings_of("--classes", "10") == ONECYCLE
    assert settings_of("--classes", "100") == CONFIG
    assert settings_of("--classes", "10", "--recipe", "adaptive") == CONFIG
    assert settings_of("--classes", "100", "--recipe", "onecycle") == ONECYCLE


def test_the_long_form_is_the_same_and_single_options_win(settings_of):
    assert settings_of("--classes", "10", "--no-focal-loss", "--no-dynamic-scheduler",
                       "--lr-scheduler", "onecycle", "--epochs", "60") == ONECYCLE
    assert settings_of("--classes", "10", "--epochs", "5", "--focal-loss",
                       "--lr-scheduler", "cosine") == ("focal_loss", False, "cosine", 5)


def test_extra_sets_are_on_for_10_classes_only(settings_of):
    both = ["static_augmentation_off-centre", "static_augmentation_blur"]
    for options, expected in ((["--classes", "10"], both),
                              (["--classes", "100"], []),
                              (["--classes", "10", "--extra-source", "none"], []),
                              (["--classes", "10", "--extra-source", both[1]], both[1:]),
                              (["--classes", "100", "--extra-source", *both], both)):
        settings_of(*options)
        assert settings_of.extra == expected


def test_config_runner_keeps_the_settings_of_config():
    config_runner = pytest.importorskip("config_runner")    # not in git
    command = config_runner._build_cmd({"name": "x", "args": []}, "m", 10, "rgb", None)
    assert command[command.index("--recipe") + 1] == "adaptive"
    assert command[command.index("--extra-source") + 1] == "none"


def test_a_resumed_run_keeps_its_settings(tmp_path):
    assert retrain_all._recipe_of(tmp_path) == "adaptive"
    assert retrain_all._extra_sources_of(tmp_path) == ["none"]
    for scheduler, dynamic, expected in (("onecycle", False, "onecycle"), ("reduce_on_plateau", True, "adaptive")):
        (tmp_path / "run.json").write_text(json.dumps(
            {"settings": {"LR_SCHEDULER_TYPE": scheduler, "USE_DYNAMIC_SCHEDULER": dynamic}}))
        assert retrain_all._recipe_of(tmp_path) == expected
    (tmp_path / "run.json").write_text(json.dumps({"sources": ["real_integra", "static_augmentation_blur"]}))
    assert retrain_all._extra_sources_of(tmp_path) == ["static_augmentation_blur"]
