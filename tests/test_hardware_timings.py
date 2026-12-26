import pandas as pd

from benchmark import results


def test_times_follow_architecture_classes_and_color(tmp_path, monkeypatch):
    timings_csv = tmp_path / "timings.csv"
    timings_csv.write_text("Architecture,Classes,Color,Board,Inference_Time_ms\n"
                           "digit_recognizer_v4,10,RGB,ESP32,100\n"
                           "digit_recognizer_v24,10,RGB,ESP32-S3,270\n", encoding="utf-8")
    monkeypatch.setattr(results, "HARDWARE_TIMINGS_CSV", str(timings_csv))
    df = pd.DataFrame({"Directory": ["digit_recognizer_v43_10cls_RGB_TQT",
                                     "digit_recognizer_v24_10cls_RGB_TQT",
                                     "digit_recognizer_v24_100cls_RGB_TQT"]})

    boards, times = results.measured_timings(df)

    assert boards == ["ESP32-S3"]
    assert times == {0: {}, 1: {"ESP32-S3": "270"}, 2: {}}
