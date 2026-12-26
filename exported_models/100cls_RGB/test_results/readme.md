# Digit Recognition Benchmark Report

## 🔌 ESP32 Hardware Simulation

> **What this is**: Each model was tested on both float32 (PC) and uint8 (ESP32-sim) inference. Models with a smaller gap between Float32 and Uint8 accuracy are more robust for real hardware deployment.

| Model | Float32 Acc | Uint8 (ESP32) | Gap | Verdict |
|-------|-------------|---------------|-----|---------|
| digit_recognizer_v37_teacher_quantized_integer_quant_uint8.tflite | 0.980 | 0.979 | +0.0% | ✅ Excellent (robust) |
| digit_recognizer_v35_quantized_integer_quant_uint8.tflite | 0.972 | 0.972 | +0.0% | ✅ Excellent (robust) |
| digit_recognizer_v24_quantized_integer_quant_uint8.tflite | 0.975 | 0.970 | +0.6% | ⚠️ Good (minor loss) |
| digit_recognizer_v24_quantized_integer_quant_uint8.tflite | 0.974 | 0.968 | +0.6% | ⚠️ Good (minor loss) |
| v23_quantized_integer_quant_uint8.tflite | 0.963 | 0.963 | +0.0% | ✅ Excellent (robust) |
| digit_recognizer_v16_quantized_integer_quant_uint8.tflite | 0.961 | 0.961 | +0.1% | ✅ Excellent (robust) |
| digit_recognizer_v35_quantized_integer_quant_uint8.tflite | 0.961 | 0.960 | +0.1% | ✅ Excellent (robust) |
| digit_recognizer_v39_quantized_integer_quant_uint8.tflite | 0.957 | 0.956 | +0.1% | ✅ Excellent (robust) |
| digit_recognizer_v23_quantized_integer_quant_uint8.tflite | 0.954 | 0.953 | +0.0% | ✅ Excellent (robust) |
| digit_recognizer_v40_quantized_integer_quant_uint8.tflite | 0.955 | 0.951 | +0.3% | ✅ Excellent (robust) |
| digit_recognizer_v38_quantized_integer_quant_uint8.tflite | 0.952 | 0.951 | +0.1% | ✅ Excellent (robust) |
| digit_recognizer_v40_quantized_integer_quant_uint8.tflite | 0.953 | 0.949 | +0.4% | ✅ Excellent (robust) |
| digit_recognizer_v39_quantized_integer_quant_uint8.tflite | 0.948 | 0.946 | +0.2% | ✅ Excellent (robust) |
| digit_recognizer_v38_quantized_integer_quant_uint8.tflite | 0.941 | 0.939 | +0.2% | ✅ Excellent (robust) |
| v16_quantized_integer_quant_uint8.tflite | 0.932 | 0.931 | +0.1% | ✅ Excellent (robust) |
| digit_recognizer_v41_quantized_integer_quant_uint8.tflite | 0.931 | 0.113 | +81.9% | ❌ Significant loss |
| digit_recognizer_v42_quantized_integer_quant_uint8.tflite | 0.942 | 0.070 | +87.2% | ❌ Significant loss |

### 📊 ESP32 Simulation Graphs

![PC vs ESP32 Accuracy](graphs/esp32/pc_vs_esp32_accuracy_quantized_full.png)

![ESP32 Accuracy Gap](graphs/esp32/esp32_accuracy_gap_quantized_full.png)

![ESP32 Accuracy vs Size](graphs/esp32/esp32_accuracy_vs_size_quantized_full.png)

---

## 📊 Executive Summary

- **Test Date**: 2026-07-12 19:58:53
- **Models Tested**: 17 quantized models
- **Best IoT Model**: **v16_quantized_integer_quant_uint8.tflite** (138.9KB, 0.932 acc, 2259 inf/s)
- **Best Float32 Accuracy**: **digit_recognizer_v37_teacher_quantized_integer_quant_uint8.tflite** (0.980)
- **Fastest Model**: **v16_quantized_integer_quant_uint8.tflite** (2259 inf/s)
- **Smallest Model**: **digit_recognizer_v38_quantized_integer_quant_uint8.tflite** (131.9 KB)

## 📈 Performance vs Size

![Accuracy vs Size](graphs/accuracy_vs_size_quantized_full.png)

## 📋 Detailed Results

| Model | Size (KB) | Float32 Acc | Inf/s | Parameters | IoT Score |
|-------|-----------|-------------|-------|------------|-----------|
| v16_quantized_integer_quant_uint8.tflite | 138.9 | 0.932 | 2259 | 271500 | 0.961 |
| digit_recognizer_v38_quantized_integer_quant_uint8.tflite | 132.1 | 0.941 | 1917 | 377100 | 0.949 |
| digit_recognizer_v38_quantized_integer_quant_uint8.tflite | 131.9 | 0.952 | 1791 | 377000 | 0.944 |
| digit_recognizer_v16_quantized_integer_quant_uint8.tflite | 138.6 | 0.961 | 1767 | 271400 | 0.933 |
| digit_recognizer_v39_quantized_integer_quant_uint8.tflite | 145.0 | 0.957 | 1688 | 374600 | 0.911 |
| digit_recognizer_v39_quantized_integer_quant_uint8.tflite | 145.3 | 0.948 | 1663 | 374700 | 0.903 |
| digit_recognizer_v41_quantized_integer_quant_uint8.tflite | 137.4 | 0.931 | 566 | 268500 | 0.813 |
| digit_recognizer_v42_quantized_integer_quant_uint8.tflite | 195.8 | 0.942 | 851 | 299900 | 0.758 |
| digit_recognizer_v35_quantized_integer_quant_uint8.tflite | 386.4 | 0.972 | 1299 | 593900 | 0.713 |
| digit_recognizer_v35_quantized_integer_quant_uint8.tflite | 386.6 | 0.961 | 1228 | 594000 | 0.701 |
| digit_recognizer_v24_quantized_integer_quant_uint8.tflite | 434.2 | 0.975 | 917 | 675600 | 0.670 |
| digit_recognizer_v24_quantized_integer_quant_uint8.tflite | 434.5 | 0.974 | 904 | 675700 | 0.668 |
| v23_quantized_integer_quant_uint8.tflite | 427.3 | 0.963 | 895 | 663400 | 0.663 |
| digit_recognizer_v40_quantized_integer_quant_uint8.tflite | 428.1 | 0.955 | 938 | 665900 | 0.663 |
| digit_recognizer_v40_quantized_integer_quant_uint8.tflite | 428.4 | 0.953 | 850 | 666000 | 0.654 |
| digit_recognizer_v23_quantized_integer_quant_uint8.tflite | 427.0 | 0.954 | 811 | 663300 | 0.651 |
| digit_recognizer_v37_teacher_quantized_integer_quant_uint8.tflite | 6752.4 | 0.980 | 184 | 7100000 | 0.522 |

## 💡 IoT-Specific Recommendations

### 🏆 Dynamic IoT Model Selection

#### 🎯 Best Overall for ESP32
- **Model**: **v16_quantized_integer_quant_uint8.tflite**
- **IoT Score**: 0.961
- **Float32 Accuracy**: 0.932
- **Size**: 138.9 KB
- **Speed**: 2259 inf/s
- **Efficiency**: 0.0067 accuracy per KB

#### 📊 IoT Model Comparison (Under 100KB)
| Model | Float32 Acc | Size | Speed | IoT Score | Use Case |
|-------|-------------|------|-------|-----------|----------|
| *No models under 100KB* | - | - | - | - | - |

#### 🔧 Alternative IoT Scenarios

**For Accuracy-Critical IoT:** Choice: digit_recognizer_v38_quantized_integer_quant_uint8.tflite, Float32 Acc: 0.952, Trade-off: 131.9KB

**For Speed-Critical IoT:** Choice: v16_quantized_integer_quant_uint8.tflite, Speed: 2259 inf/s, Trade-off: 0.932 accuracy

**For Memory-Constrained IoT:** Choice: digit_recognizer_v38_quantized_integer_quant_uint8.tflite, Size: 131.9KB, Trade-off: 0.952 accuracy

---
*Report generated automatically by Digit Recognition Benchmarking Tool*
