# Digit Recognition Benchmark Report

## 🔌 ESP32 Hardware Simulation

> **What this is**: Each model was tested on both float32 (PC) and uint8 (ESP32-sim) inference. Models with a smaller gap between Float32 and Uint8 accuracy are more robust for real hardware deployment.

| Model | Float32 Acc | Uint8 (ESP32) | Gap | Verdict |
|-------|-------------|---------------|-----|---------|
| digit_recognizer_v43_quantized_integer_quant_uint8.tflite | 0.980 | 0.980 | -0.0% | ✅ Excellent (robust) |
| digit_recognizer_v46_quantized_integer_quant_uint8.tflite | 0.979 | 0.979 | +0.0% | ✅ Excellent (robust) |
| digit_recognizer_v16_quantized_integer_quant_uint8.tflite | 0.978 | 0.978 | -0.0% | ✅ Excellent (robust) |
| digit_recognizer_v24_quantized_integer_quant_uint8.tflite | 0.970 | 0.970 | -0.0% | ✅ Excellent (robust) |
| digit_recognizer_v40_quantized_integer_quant_uint8.tflite | 0.970 | 0.969 | +0.0% | ✅ Excellent (robust) |
| digit_recognizer_v23_quantized_integer_quant_uint8.tflite | 0.961 | 0.961 | +0.0% | ✅ Excellent (robust) |
| digit_recognizer_v3_quantized_integer_quant_uint8.tflite | 0.949 | 0.949 | +0.0% | ✅ Excellent (robust) |

### 📊 ESP32 Simulation Graphs

![PC vs ESP32 Accuracy](graphs/esp32/pc_vs_esp32_accuracy_quantized_full.png)

![ESP32 Accuracy Gap](graphs/esp32/esp32_accuracy_gap_quantized_full.png)

![ESP32 Accuracy vs Size](graphs/esp32/esp32_accuracy_vs_size_quantized_full.png)

---

## 📊 Executive Summary

- **Test Date**: 2026-12-26 12:35:40
- **Models Tested**: 7 quantized models
- **Best IoT Model**: **digit_recognizer_v3_quantized_integer_quant_uint8.tflite** (37.3KB, 0.949 acc, 4478 inf/s)
- **Best Float32 Accuracy**: **digit_recognizer_v43_quantized_integer_quant_uint8.tflite** (0.980)
- **Fastest Model**: **digit_recognizer_v40_quantized_integer_quant_uint8.tflite** (5733 inf/s)
- **Smallest Model**: **digit_recognizer_v3_quantized_integer_quant_uint8.tflite** (37.3 KB)

## 📈 Performance vs Size

![Accuracy vs Size](graphs/accuracy_vs_size_quantized_full.png)

## 📋 Detailed Results

| Model | Size (KB) | Float32 Acc | Inf/s | Parameters | IoT Score | ESP32 (ms) | ESP32-S3 (ms) |
|-------|-----------|-------------|-------|------------|-----------|---|---|
| digit_recognizer_v3_quantized_integer_quant_uint8.tflite | 37.3 | 0.949 | 4478 | 95300 | 0.941 | — | — |
| digit_recognizer_v40_quantized_integer_quant_uint8.tflite | 50.4 | 0.970 | 5733 | 105600 | 0.917 | 890 | — |
| digit_recognizer_v23_quantized_integer_quant_uint8.tflite | 61.7 | 0.961 | 3285 | 145900 | 0.786 | — | — |
| digit_recognizer_v24_quantized_integer_quant_uint8.tflite | 68.9 | 0.970 | 3256 | 159400 | 0.771 | 2200 | 270 |
| digit_recognizer_v46_quantized_integer_quant_uint8.tflite | 94.9 | 0.979 | 1408 | 194300 | 0.666 | 3100 | — |
| digit_recognizer_v43_quantized_integer_quant_uint8.tflite | 137.5 | 0.980 | 1190 | 252400 | 0.623 | 3820 | 420 |
| digit_recognizer_v16_quantized_integer_quant_uint8.tflite | 128.0 | 0.978 | 991 | 262500 | 0.621 | — | — |

The board columns are inference times measured on real hardware (`benchmark/hardware_timings.csv`); — means not measured. Inf/s is measured on the PC and the IoT Score does not use the board times.

## 💡 IoT-Specific Recommendations

### 🏆 Dynamic IoT Model Selection

#### 🎯 Best Overall for ESP32
- **Model**: **digit_recognizer_v3_quantized_integer_quant_uint8.tflite**
- **IoT Score**: 0.941
- **Float32 Accuracy**: 0.949
- **Size**: 37.3 KB
- **Speed**: 4478 inf/s
- **Efficiency**: 0.0255 accuracy per KB

#### 📊 IoT Model Comparison (Under 100KB)
| Model | Float32 Acc | Size | Speed | IoT Score | Use Case |
|-------|-------------|------|-------|-----------|----------|
| digit_recognizer_v3_quantized_integer_quant_uint8.tflite | 0.949 | 37.3KB | 4478/s | 0.941 | 🏆 **BEST BALANCED** |
| digit_recognizer_v40_quantized_integer_quant_uint8.tflite | 0.970 | 50.4KB | 5733/s | 0.917 | ⚡ Fastest |
| digit_recognizer_v23_quantized_integer_quant_uint8.tflite | 0.961 | 61.7KB | 3285/s | 0.786 | Alternative |
| digit_recognizer_v24_quantized_integer_quant_uint8.tflite | 0.970 | 68.9KB | 3256/s | 0.771 | Alternative |
| digit_recognizer_v46_quantized_integer_quant_uint8.tflite | 0.979 | 94.9KB | 1408/s | 0.666 | 🎯 Best Accuracy |

#### 🔧 Alternative IoT Scenarios

**For Accuracy-Critical IoT:** Choice: digit_recognizer_v46_quantized_integer_quant_uint8.tflite, Float32 Acc: 0.979, Trade-off: 94.9KB

**For Speed-Critical IoT:** Choice: digit_recognizer_v40_quantized_integer_quant_uint8.tflite, Speed: 5733 inf/s, Trade-off: 0.970 accuracy

**For Memory-Constrained IoT:** Choice: digit_recognizer_v3_quantized_integer_quant_uint8.tflite, Size: 37.3KB, Trade-off: 0.949 accuracy

---
*Report generated automatically by Digit Recognition Benchmarking Tool*
