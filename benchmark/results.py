"""
benchmark/results.py
====================
Result analysis, confusion matrices, CSV generation, and summary tables
for TFLite model benchmarking.

Extracted from bench_predict.py.
"""

import csv
import logging
import os
import random
import shutil
import time
from collections import Counter
from datetime import datetime

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import config as params
from utils.predictions import FAILED, accuracy_summary, save_predictions
from .predictor import TFLiteDigitPredictor, get_model_metadata, get_model_parameters_count
from .data import load_held_out_test, load_test_dataset_with_labels, trained_on_same_split

logger = logging.getLogger(__name__)

# Try tabulate with fallback
try:
    from tabulate import tabulate
except ImportError:
    def tabulate(table_data, headers=None, tablefmt=None, stralign=None):
        if not table_data:
            return ""
        if not headers:
            headers = [f"Col{i}" for i in range(len(table_data[0]))]
        cols = list(zip(*([headers] + table_data)))
        col_widths = [max(len(str(x)) for x in col) for col in cols]
        lines = []
        header_line = " | ".join(f"{str(h):{w}}" for h, w in zip(headers, col_widths))
        lines.append(header_line)
        lines.append("-" * len(header_line))
        for row in table_data:
            lines.append(" | ".join(f"{str(val):{w}}" for val, w in zip(row, col_widths)))
        return "\n".join(lines)


# ── Model Evaluation ──────────────────────────────────────────────────────

def _run(predict, image, **kwargs):
    """(class, confidence) of one inference; (FAILED, 0.0) when it fails."""
    try:
        prediction, confidence, _ = predict(image, **kwargs)
    except Exception as e:
        logger.debug(f"Prediction error: {e}")
        return FAILED, 0.0
    return (int(prediction), float(confidence)) if prediction >= 0 else (FAILED, 0.0)


def _is_correct(prediction, true_label, num_classes, tolerance):
    """Rule of the *_Accuracy columns: within `tolerance` on the 0-9.9 dial. Failures are wrong.

    With 100 classes and tolerance 0.1, float rounding accepts only some of the neighbouring
    tenths. Kept as it is so that new figures compare with older CSV files; the *_Exact and
    *_Within_Tenth columns do not have this problem.
    """
    if prediction < 0:
        return False
    scale = num_classes / 10.0
    diff = abs(float(true_label) / scale - float(prediction) / scale) % 10.0
    return min(diff, 10.0 - diff) <= tolerance


def held_out_dir(input_dir):
    """Where results on the held-out test set go, apart from those on all images."""
    return os.path.join(input_dir, "held_out")


def test_model_on_dataset(model_path, num_test_images=0, debug=False,
                          use_all_datasets=True, collect_failed=False,
                          model_name=None, tolerance=0.1,
                          simulate_esp32=False, model_path_float32=None,
                          model_path_uint8=None, split='all',
                          sensor_noise=False, predictions_path=None):
    """Test a model on random images from dataset and return accuracy and performance metrics.

    When both model_path_float32 and model_path_uint8 are provided:
      - Float32 accuracy: predict() on the float32 model (true PC inference)
      - Uint8 accuracy:    predict_esp32() on the uint8 model (ESP32 simulation)
    Otherwise falls back to using model_path for both (legacy behaviour).

    Args:
        simulate_esp32: If True, also run ESP32-simulated inference and return its accuracy.
        split: 'all' (every image, training images included) or 'test' (held-out originals).
        sensor_noise: add seeded ±1 pixel noise to the ESP32-simulated inference.
        predictions_path: with split='test', write every class score there (.npz).
    A failed inference counts as a wrong answer.
    Returns:
        (float32_accuracy, total_tested, avg_inference_time, inferences_per_second,
         failed_predictions, all_predictions_lite, uint8_accuracy, accuracy_real_only,
         float32_accuracy_raw, uint8_accuracy_raw, details)
        details: {'float32': ..., 'uint8': ..., 'same_split': ...}; see accuracy_summary().
        A model without a float32 (or uint8) file has None there.
    """
    # Determine which models to use for each inference path
    path_predict = model_path_float32 or model_path      # predict() on float32 if available
    path_esp32 = model_path_uint8 or model_path          # predict_esp32() on uint8 if available

    try:
        predictor_pc = TFLiteDigitPredictor(path_predict)
    except Exception as e:
        logger.error(f"Skipping model {path_predict}: {e}")
        return 0.0, 0, 0.0, 0.0, [], [], 0.0, 0.0, 0.0, 0.0, {}

    predictor_esp = None
    if simulate_esp32 and path_esp32 != path_predict:
        try:
            predictor_esp = TFLiteDigitPredictor(path_esp32)
        except Exception as e:
            logger.warning(f"Could not load uint8 model for ESP32 sim: {path_esp32}: {e}")
            predictor_esp = predictor_pc  # fallback
    elif simulate_esp32:
        predictor_esp = predictor_pc

    correct_predictions = 0
    total_tested = 0
    total_inference_time = 0.0
    failed_predictions = []
    all_predictions_lite = []

    # Real-only vs full-set counters
    correct_real = 0
    total_real = 0

    # ESP32 simulation counters (runs on uint8 model)
    esp32_correct = 0

    # Load test data
    names = sources = digest = None
    if split == 'test':
        test_data, names, sources, digest = load_held_out_test(num_test_images)
    else:
        test_data = load_test_dataset_with_labels(num_test_images, use_all_datasets)

    if not test_data:
        logger.error("No test data available")
        return 0.0, 0, 0.0, 0.0, [], [], 0.0, 0.0, 0.0, 0.0, {}

    # Warm-up runs
    if len(test_data) > 0:
        warmup_image, _, _, _ = test_data[0]
        if warmup_image is not None:
            try:
                predictor_pc.predict(warmup_image, debug=False)
            except:
                pass

    # Test with progress bar
    if debug:
        test_iterator = test_data
        print(f"Testing {len(test_data)} images in debug mode...")
    else:
        test_iterator = tqdm(test_data, desc=f"Testing {os.path.basename(model_path)}", leave=False)

    noise_rng = np.random.default_rng(0) if sensor_noise else None
    labels, pc_classes, esp32_classes = [], [], []
    pc_scores, esp32_scores = [], []

    def scores_of(predictor, prediction):
        if prediction < 0:
            return np.full(predictor.num_classes, np.nan, dtype=np.float32)
        return predictor.last_scores

    for image, true_label, original_fname, is_augmented in test_iterator:
        # ── Float32 inference path ──
        start_time = time.perf_counter()
        prediction, confidence = _run(predictor_pc.predict, image, debug=debug)
        total_inference_time += (time.perf_counter() - start_time) * 1000

        labels.append(int(true_label))
        pc_classes.append(prediction)
        if predictions_path:
            pc_scores.append(scores_of(predictor_pc, prediction))

        num_classes = predictor_pc.num_classes
        correct = _is_correct(prediction, true_label, num_classes, tolerance)
        if debug:
            print(f"{'✓' if correct else '✗'} Float32: {prediction} (true: {true_label}, confidence: {confidence:.3f})")
        if correct:
            correct_predictions += 1
            if not is_augmented:
                correct_real += 1
        else:
            failed_predictions.append({
                'image': image,
                'true_label': true_label,
                'predicted_label': prediction,
                'confidence': confidence,
                'model': model_name or os.path.basename(model_path),
                'image_source': 'dataset',
                'original_fname': original_fname,
                'num_classes': num_classes,
            })

        if not is_augmented:
            total_real += 1

        all_predictions_lite.append({
            'true_label': true_label,
            'predicted_label': prediction,
            'model': model_name or os.path.basename(model_path),
            'num_classes': num_classes,
            'tolerance': tolerance,
        })

        # ── Uint8 (ESP32) inference path ──
        if predictor_esp is not None:
            esp32_prediction, _ = _run(predictor_esp.predict_esp32, image, debug=debug, noise_rng=noise_rng)
            esp32_classes.append(esp32_prediction)
            if predictions_path:
                esp32_scores.append(scores_of(predictor_esp, esp32_prediction))
            if _is_correct(esp32_prediction, true_label, predictor_esp.num_classes, tolerance):
                esp32_correct += 1

        total_tested += 1

    # Exact figures, each under the kind of file that really ran
    details = {'float32': None, 'uint8': None,
               'same_split': trained_on_same_split(model_path, digest) if split == 'test' else None}
    kept_scores = {}
    for predictor, classes, scores in ((predictor_pc, pc_classes, pc_scores),
                                       (predictor_esp, esp32_classes, esp32_scores)):
        if classes:
            kind = 'uint8' if predictor.is_quantized else 'float32'
            if details[kind] is None or predictor is predictor_esp:
                details[kind] = accuracy_summary(labels, classes, predictor.num_classes)
                kept_scores[kind] = scores
    if predictions_path and split == 'test':
        save_predictions(predictions_path, names, sources, labels,
                         kept_scores.get('float32'), kept_scores.get('uint8'))

    # Calculate metrics
    float32_accuracy = correct_predictions / total_tested if total_tested > 0 else 0.0
    avg_inference_time = total_inference_time / total_tested if total_tested > 0 else 0.0
    inferences_per_second = 1000 / avg_inference_time if avg_inference_time > 0 else 0.0
    float32_accuracy_real_only = correct_real / total_real if total_real > 0 else 0.0
    uint8_accuracy = esp32_correct / total_tested if total_tested > 0 and simulate_esp32 else 0.0

    # Verify failed count
    expected_failed = total_tested - correct_predictions
    if len(failed_predictions) != expected_failed:
        print(f"❌ CRITICAL ERROR: Failed count mismatch for {model_name}!")
        print(f"   Expected failed: {expected_failed} (total_tested: {total_tested} - correct: {correct_predictions})")
        print(f"   Actual failed collected: {len(failed_predictions)}")

    if debug:
        print(f"Float32 accuracy: {float32_accuracy:.3f} ({correct_predictions}/{total_tested})")
        print(f"Real-only accuracy: {float32_accuracy_real_only:.3f} ({correct_real}/{total_real})")
        if simulate_esp32:
            print(f"Uint8 (ESP32-sim) accuracy: {uint8_accuracy:.3f} ({esp32_correct}/{total_tested})")
        print(f"Failed predictions: {len(failed_predictions)}")
        print(f"Average inference time: {avg_inference_time:.2f} ms")
        print(f"Inferences per second: {inferences_per_second:.0f}")

    return (float32_accuracy, total_tested, avg_inference_time, inferences_per_second,
            failed_predictions, all_predictions_lite, uint8_accuracy, float32_accuracy_real_only,
            float32_accuracy, uint8_accuracy, details)


# ── Results Presentation ──────────────────────────────────────────────────

def generate_confusion_matrix(all_results, output_dir=None):
    """Generate a confusion matrix heatmap and per-class accuracy CSV from all predictions.

    Args:
        all_results: list of dicts with keys 'true_label', 'predicted_label', 'model'
        output_dir: directory where test_results/ will be written
    """
    if output_dir is None:
        output_dir = params.OUTPUT_DIR

    if not all_results:
        return {}

    graphs_dir = os.path.join(output_dir, "test_results", "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    results_dir = os.path.join(output_dir, "test_results")

    # Group by model
    model_results = {}
    for r in all_results:
        m = r.get('model', 'unknown')
        if m not in model_results:
            model_results[m] = []
        model_results[m].append(r)

    generated_files = {}

    for model_name, m_results in model_results.items():
        y_true = [r['true_label'] for r in m_results]
        y_pred = [r['predicted_label'] for r in m_results]
        num_classes = m_results[0].get('num_classes', params.NB_CLASSES)
        tolerance = m_results[0].get('tolerance', 0.1)

        classes = sorted(set(y_true) | set(y_pred))
        n = len(classes)
        idx = {c: i for i, c in enumerate(classes)}

        # Build confusion matrix
        cm = np.zeros((n, n), dtype=int)
        for yt, yp in zip(y_true, y_pred):
            cm[idx[yt], idx[yp]] += 1

        # Plot heatmap
        fig_size = max(10, n // 2)
        plt.figure(figsize=(fig_size, fig_size))
        row_sums = cm.sum(axis=1, keepdims=True).clip(1)
        cm_norm = cm.astype(float) / row_sums

        plt.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
        plt.colorbar(label='Fraction of true class')
        tick_labels = [str(c) for c in classes]
        plt.xticks(range(n), tick_labels, rotation=90, fontsize=max(6, 10 - n // 15))
        plt.yticks(range(n), tick_labels, fontsize=max(6, 10 - n // 15))
        plt.xlabel('Predicted label', fontsize=12)
        plt.ylabel('True label', fontsize=12)
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()

        safe_model_name = "".join(c for c in model_name if c.isalnum() or c in ('_', '-')).rstrip().replace('.tflite', '')
        cm_filename = f"confusion_matrix_{safe_model_name}.png"
        cm_path = os.path.join(graphs_dir, cm_filename)
        plt.savefig(cm_path, dpi=200, bbox_inches='tight')
        plt.close()

        # Per-class accuracy CSV
        per_class_dir = os.path.join(results_dir, "per_class_accuracy")
        os.makedirs(per_class_dir, exist_ok=True)
        per_class_rows = []
        for c in classes:
            if c < 0:
                continue
            ci = idx[c]
            total = cm[ci].sum()
            correct = 0
            scale = num_classes / 10.0
            c_digit = float(c) / scale
            for yp_class in classes:
                if yp_class < 0:        # failed inference: never correct
                    continue
                yp_digit = float(yp_class) / scale
                diff = abs(c_digit - yp_digit) % 10.0
                circular_diff = min(diff, 10.0 - diff)
                if circular_diff <= tolerance:
                    correct += cm[ci, idx[yp_class]]

            per_class_rows.append({
                'Class': c,
                'Total': int(total),
                'Correct': int(correct),
                'Accuracy': f"{correct / total:.4f}" if total > 0 else 'N/A',
            })

        csv_filename = f"per_class_accuracy_{safe_model_name}.csv"
        per_class_csv = os.path.join(per_class_dir, csv_filename)
        with open(per_class_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['Class', 'Total', 'Correct', 'Accuracy'])
            writer.writeheader()
            writer.writerows(per_class_rows)

        generated_files[model_name] = (cm_path, per_class_csv)

    print(f"   🔢 Generated confusion matrices and CSVs for {len(generated_files)} models")
    return generated_files


def generate_comparison_graphs(results, quantized_only=True, use_all_datasets=True,
                                output_dir=None, simulate_esp32=False):
    """Generate separate comparison graphs for the benchmark results."""
    if output_dir is None:
        output_dir = params.OUTPUT_DIR

    graphs_dir = os.path.join(output_dir, "test_results", "graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    quant_suffix = "quantized" if quantized_only else "all"
    dataset_suffix = "full" if use_all_datasets else "sampled"

    # Prepare data (use Float32_Accuracy for main accuracy graphs)
    plot_data = []
    for result in results:
        accuracy = float(result['Float32_Accuracy'])
        inferences_per_second = float(result['Inf/s'])
        if accuracy > 0 and inferences_per_second > 0:
            dir_name = result['Directory']
            model_name = result['Model']
            label = f"{dir_name}\n{model_name.replace('.tflite', '')}"
            params_str = result['Params']
            if 'M' in params_str:
                params_val = float(params_str.replace('M', '')) * 1_000_000
            elif 'K' in params_str:
                params_val = float(params_str.replace('K', '')) * 1_000
            else:
                params_val = float(params_str)
            plot_data.append({
                'label': label, 'directory': dir_name, 'model_name': model_name,
                'accuracy': accuracy * 100,
                'inferences_per_second': inferences_per_second,
                'size_kb': float(result['Size (KB)']),
                'parameters_million': params_val / 1_000_000,
            })

    # Uint8 (ESP32) plot data
    esp32_plot_data = []
    if simulate_esp32:
        for result in results:
            uint8_acc = float(result.get('Uint8_Accuracy', 0.0))
            pc_acc = float(result['Float32_Accuracy'])
            inferences_per_second = float(result['Inf/s'])
            if uint8_acc > 0 and inferences_per_second > 0:
                dir_name = result['Directory']
                model_name = result['Model']
                label = f"{dir_name}\n{model_name.replace('.tflite', '')}"
                params_str = result['Params']
                if 'M' in params_str:
                    params_val = float(params_str.replace('M', '')) * 1_000_000
                elif 'K' in params_str:
                    params_val = float(params_str.replace('K', '')) * 1_000
                else:
                    params_val = float(params_str)
                esp32_plot_data.append({
                    'label': label, 'directory': dir_name, 'model_name': model_name,
                    'accuracy': uint8_acc * 100, 'pc_accuracy': pc_acc * 100,
                    'inferences_per_second': inferences_per_second,
                    'size_kb': float(result['Size (KB)']),
                    'parameters_million': params_val / 1_000_000,
                })

    if not plot_data:
        print("⚠️  No valid data points to generate comparison graphs.")
        return []

    labels = [d['label'] for d in plot_data]
    accuracies = [d['accuracy'] for d in plot_data]
    inferences_per_second = [d['inferences_per_second'] for d in plot_data]
    sizes_kb = [d['size_kb'] for d in plot_data]
    parameters = [d['parameters_million'] for d in plot_data]
    model_names = [d['model_name'] for d in plot_data]

    graph_paths = []
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    markers = ['o', 's', 'D', '^', 'v', '<', '>', 'p', '*', 'h', 'H', '+', 'x', 'd']

    # Graph 1: Accuracy vs Speed
    plt.figure(figsize=(14, 10))
    for i, (label, x, y) in enumerate(zip(labels, inferences_per_second, accuracies)):
        plt.scatter(x, y, c=[colors[i]], s=120, marker=markers[i % len(markers)],
                    alpha=0.8, label=label, edgecolors='black', linewidth=0.5)
    plt.xlabel('Inferences per Second', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(f'Accuracy vs Speed\n({quant_suffix}, {dataset_suffix})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=9)
    plt.tight_layout()
    graph1_path = os.path.join(graphs_dir, f"accuracy_vs_speed_{quant_suffix}_{dataset_suffix}.png")
    plt.savefig(graph1_path, dpi=300, bbox_inches='tight')
    plt.close()
    graph_paths.append(graph1_path)

    # Graph 2: Model Size vs Accuracy
    plt.figure(figsize=(14, 10))
    scatter = plt.scatter(sizes_kb, accuracies, c=parameters, s=100, alpha=0.7, cmap='viridis')
    for i, (label, x, y) in enumerate(zip(labels, sizes_kb, accuracies)):
        plt.annotate(label.split('\n')[0], (x, y), xytext=(8, 8), textcoords='offset points',
                     fontsize=8, alpha=0.9,
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    plt.xlabel('Model Size (KB)', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(f'Accuracy vs Model Size\n({quant_suffix}, {dataset_suffix})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter)
    cbar.set_label('Parameters (Millions)', fontsize=10)
    plt.tight_layout()
    graph2_path = os.path.join(graphs_dir, f"accuracy_vs_size_{quant_suffix}_{dataset_suffix}.png")
    plt.savefig(graph2_path, dpi=300, bbox_inches='tight')
    plt.close()
    graph_paths.append(graph2_path)

    # Graph 3: Parameters vs Speed
    plt.figure(figsize=(14, 10))
    for i, (label, x, y) in enumerate(zip(labels, parameters, inferences_per_second)):
        plt.scatter(x, y, c=[colors[i]], s=120, marker=markers[i % len(markers)],
                    alpha=0.8, label=label, edgecolors='black', linewidth=0.5)
    plt.xlabel('Parameters (Millions)', fontsize=12)
    plt.ylabel('Inferences per Second', fontsize=12)
    plt.title(f'Speed vs Model Complexity\n({quant_suffix}, {dataset_suffix})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=9)
    plt.tight_layout()
    graph3_path = os.path.join(graphs_dir, f"speed_vs_complexity_{quant_suffix}_{dataset_suffix}.png")
    plt.savefig(graph3_path, dpi=300, bbox_inches='tight')
    plt.close()
    graph_paths.append(graph3_path)

    # Graph 4: Inference Speed Bar Chart
    plt.figure(figsize=(16, 10))
    y_pos = np.arange(len(labels))
    bars = plt.barh(y_pos, inferences_per_second, color=colors, alpha=0.7)
    plt.yticks(y_pos, [label.split('\n')[0] for label in labels], fontsize=10)
    plt.xlabel('Inferences per Second', fontsize=12)
    plt.title(f'Inference Speed Comparison\n({quant_suffix}, {dataset_suffix})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    for i, (bar, acc, speed) in enumerate(zip(bars, accuracies, inferences_per_second)):
        plt.text(bar.get_width() + max(inferences_per_second) * 0.01,
                 bar.get_y() + bar.get_height() / 2,
                 f'{int(speed)} inf/s\n{acc:.1f}% acc',
                 ha='left', va='center', fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9))
    legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], alpha=0.7,
                                     label=f"{labels[i].split(chr(10))[0]}\n{model_names[i]}")
                       for i in range(len(labels))]
    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left',
               borderaxespad=0., fontsize=8)
    plt.tight_layout()
    graph4_path = os.path.join(graphs_dir, f"speed_comparison_{quant_suffix}_{dataset_suffix}.png")
    plt.savefig(graph4_path, dpi=300, bbox_inches='tight')
    plt.close()
    graph_paths.append(graph4_path)

    # Graph 5: Accuracy Bar Chart
    plt.figure(figsize=(16, 10))
    y_pos = np.arange(len(labels))
    bar_colors = ['lightgreen' if acc == max(accuracies) else colors[i] for i, acc in enumerate(accuracies)]
    bars = plt.barh(y_pos, accuracies, color=bar_colors, alpha=0.7)
    plt.yticks(y_pos, [label.split('\n')[0] for label in labels], fontsize=10)
    plt.xlabel('Accuracy (%)', fontsize=12)
    plt.title(f'Accuracy Comparison\n({quant_suffix}, {dataset_suffix})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    for i, (bar, acc, speed) in enumerate(zip(bars, accuracies, inferences_per_second)):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f'{acc:.1f}% acc\n{int(speed)} inf/s',
                 ha='left', va='center', fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9))
    legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], alpha=0.7,
                                     label=f"{labels[i].split(chr(10))[0]}\n{model_names[i]}")
                       for i in range(len(labels))]
    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left',
               borderaxespad=0., fontsize=8)
    plt.tight_layout()
    graph5_path = os.path.join(graphs_dir, f"accuracy_comparison_{quant_suffix}_{dataset_suffix}.png")
    plt.savefig(graph5_path, dpi=300, bbox_inches='tight')
    plt.close()
    graph_paths.append(graph5_path)

    # ESP32-specific graphs
    if simulate_esp32 and esp32_plot_data:
        esp32_graphs_dir = os.path.join(graphs_dir, "esp32")
        os.makedirs(esp32_graphs_dir, exist_ok=True)

        esp32_labels = [d['label'] for d in esp32_plot_data]
        esp32_accuracies = [d['accuracy'] for d in esp32_plot_data]
        esp32_pc_accuracies = [d['pc_accuracy'] for d in esp32_plot_data]
        esp32_sizes_kb = [d['size_kb'] for d in esp32_plot_data]

        # ESP32 Graph 1: PC vs ESP32 Accuracy
        plt.figure(figsize=(16, 10))
        y_pos = np.arange(len(esp32_labels))
        bar_height = 0.35
        bars1 = plt.barh(y_pos - bar_height / 2, esp32_pc_accuracies, bar_height,
                         color='steelblue', alpha=0.7, label='PC Accuracy')
        bars2 = plt.barh(y_pos + bar_height / 2, esp32_accuracies, bar_height,
                         color='coral', alpha=0.7, label='ESP32 Sim.')
        plt.yticks(y_pos, [label.split('\n')[0] for label in esp32_labels], fontsize=10)
        plt.xlabel('Accuracy (%)', fontsize=12)
        plt.title(f'PC vs ESP32-Simulated Accuracy\n({quant_suffix}, {dataset_suffix})',
                  fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')
        plt.legend(fontsize=11)
        for i, (bar1, bar2, pc_acc, esp32_acc) in enumerate(
                zip(bars1, bars2, esp32_pc_accuracies, esp32_accuracies)):
            gap = pc_acc - esp32_acc
            plt.text(max(bar1.get_width(), bar2.get_width()) + 0.5,
                     bar1.get_y() + bar1.get_height() / 2,
                     f'PC:{pc_acc:.1f}% ESP32:{esp32_acc:.1f}% Gap:{gap:+.1f}%',
                     ha='left', va='center', fontsize=8,
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9))
        plt.tight_layout()
        esp32_graph1 = os.path.join(esp32_graphs_dir,
                                    f"pc_vs_esp32_accuracy_{quant_suffix}_{dataset_suffix}.png")
        plt.savefig(esp32_graph1, dpi=300, bbox_inches='tight')
        plt.close()
        graph_paths.append(esp32_graph1)

        # ESP32 Graph 2: Accuracy Gap
        gaps = [pc - esp for pc, esp in zip(esp32_pc_accuracies, esp32_accuracies)]
        sorted_indices = np.argsort(gaps)[::-1]
        plt.figure(figsize=(14, 8))
        sorted_labels = [esp32_labels[i].split('\n')[0] for i in sorted_indices]
        sorted_gaps = [gaps[i] for i in sorted_indices]
        colors_gap = ['red' if g > 2 else 'orange' if g > 1 else 'green' for g in sorted_gaps]
        bars = plt.barh(range(len(sorted_gaps)), sorted_gaps, color=colors_gap, alpha=0.7)
        plt.yticks(range(len(sorted_gaps)), sorted_labels, fontsize=10)
        plt.xlabel('Accuracy Gap (PC - ESP32) %', fontsize=12)
        plt.title(f'ESP32 Accuracy Degradation\n({quant_suffix}, {dataset_suffix})',
                  fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        for i, (bar, gap) in enumerate(zip(bars, sorted_gaps)):
            plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                     f'{gap:+.1f}%', ha='left', va='center', fontsize=9)
        plt.tight_layout()
        esp32_graph2 = os.path.join(esp32_graphs_dir,
                                    f"esp32_accuracy_gap_{quant_suffix}_{dataset_suffix}.png")
        plt.savefig(esp32_graph2, dpi=300, bbox_inches='tight')
        plt.close()
        graph_paths.append(esp32_graph2)

        # ESP32 Graph 3: ESP32 Accuracy vs Size
        plt.figure(figsize=(14, 10))
        scatter = plt.scatter(esp32_sizes_kb, esp32_accuracies, c=esp32_accuracies,
                              s=100, alpha=0.7, cmap='RdYlGn')
        for i, (label, x, y) in enumerate(zip(esp32_labels, esp32_sizes_kb, esp32_accuracies)):
            plt.annotate(label.split('\n')[0], (x, y), xytext=(8, 8),
                         textcoords='offset points', fontsize=8, alpha=0.9,
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        plt.xlabel('Model Size (KB)', fontsize=12)
        plt.ylabel('ESP32-Sim Accuracy (%)', fontsize=12)
        plt.title(f'ESP32-Sim Accuracy vs Model Size\n({quant_suffix}, {dataset_suffix})',
                  fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter)
        cbar.set_label('ESP32 Accuracy (%)', fontsize=10)
        plt.tight_layout()
        esp32_graph3 = os.path.join(esp32_graphs_dir,
                                    f"esp32_accuracy_vs_size_{quant_suffix}_{dataset_suffix}.png")
        plt.savefig(esp32_graph3, dpi=300, bbox_inches='tight')
        plt.close()
        graph_paths.append(esp32_graph3)

    print(f"📊 Generated {len(graph_paths)} comparison graphs:")
    for path in graph_paths:
        print(f"   📈 {os.path.basename(path)}")

    return graph_paths


# ── Batch Testing ─────────────────────────────────────────────────────────

def test_all_models(num_test_images=0, quantized_only=False, debug=False,
                    use_all_datasets=True, list_failed=False, save_failed=False,
                    subfolder=None, input_dir=None, exclude_model=None,
                    override_classes=None, override_color=None,
                    model_list=None, tolerance=0.1, update_csv=False,
                    iot_compat=True, simulate_esp32=False, split='all',
                    sensor_noise=False):
    """Test all valid models with optional subfolder filtering and model exclusion."""
    from .data import get_all_models, configure_parameters_for_model

    if input_dir is None:
        input_dir = params.OUTPUT_DIR

    models = get_all_models(quantized_only=quantized_only, subfolder=subfolder,
                            input_dir=input_dir, exclude_model=exclude_model,
                            debug=debug, model_list=model_list, iot_compat=iot_compat)

    if not models:
        if subfolder:
            print(f"No models found in subfolder '{subfolder}'")
        else:
            print("No models found to test.")
        return

    # Auto-configure dataset params
    if models:
        configure_parameters_for_model(models[0]['directory'],
                                       override_classes=override_classes,
                                       override_color=override_color)

    output_dir = held_out_dir(input_dir) if split == 'test' else input_dir

    subfolder_info = f" in subfolder '{subfolder}'" if subfolder else ""
    if split == 'test':
        print(f"\nTesting {len(models)} models{subfolder_info} on held-out test images only...")
    elif use_all_datasets or num_test_images == 0:
        print(f"\nTesting {len(models)} models{subfolder_info} on ALL available images from all datasets...")
    else:
        print(f"\nTesting {len(models)} models{subfolder_info} on {num_test_images} images...")
    print("-" * 80)

    results = []
    all_failed_predictions = []
    all_predictions = []

    if debug:
        model_iterator = models
        print("Debug mode - showing detailed results for each model")
    else:
        model_iterator = tqdm(models, desc="Testing all models")

    for model_info in model_iterator:
        if debug:
            print(f"\n🔍 Testing model: {model_info['directory']}/{model_info['name']}")

        results_data = test_model_on_dataset(
            model_info['path'],
            num_test_images=num_test_images,
            debug=debug,
            use_all_datasets=use_all_datasets,
            collect_failed=(list_failed or save_failed),
            model_name=model_info['name'],
            tolerance=tolerance,
            simulate_esp32=simulate_esp32,
            model_path_float32=model_info.get('path_float32'),
            model_path_uint8=model_info.get('path_uint8'),
            split=split,
            sensor_noise=sensor_noise,
            predictions_path=os.path.join(
                output_dir, "predictions",
                f"{model_info['directory']}__{model_info['name']}".replace("\\", "_").replace("/", "_") + ".npz",
            ) if split == 'test' else None,
        )

        if results_data is None or results_data[1] == 0:
            if debug:
                print(f"⚠️  Skipping results for {model_info['name']} due to failure")
            continue

        (float32_accuracy, tested_count, avg_inference_time, inferences_per_second,
         failed_predictions, all_predictions_lite, uint8_accuracy, float32_accuracy_real_only,
         _, _, details) = results_data
        float32, uint8 = details['float32'] or {}, details['uint8'] or {}

        all_predictions.extend(all_predictions_lite)
        for failure in failed_predictions:
            failure['model_directory'] = model_info['directory']
            all_failed_predictions.append(failure)

        params_count = model_info['parameters']
        if params_count >= 1_000_000:
            params_str = f"{params_count/1_000_000:.1f}M"
        elif params_count >= 1_000:
            params_str = f"{params_count/1_000:.1f}K"
        else:
            params_str = f"{params_count}"

        results.append({
            'Model': model_info['name'],
            'Directory': model_info['directory'],
            'Type': model_info['type'],
            'Params': params_str,
            'Params_Raw': params_count,
            'Size (KB)': f"{model_info['size_kb']:.1f}",
            'Size_Raw': model_info['size_kb'],
            'Float32_Accuracy': f"{float32_accuracy:.4f}",
            'Float32_Accuracy_Raw': float32_accuracy,
            'Float32_Accuracy_RealOnly': f"{float32_accuracy_real_only:.4f}",
            'Float32_Accuracy_RealOnly_Raw': float32_accuracy_real_only,
            'Uint8_Accuracy': f"{uint8_accuracy:.4f}",
            'Uint8_Accuracy_Raw': uint8_accuracy,
            'Inf Time (ms)': f"{avg_inference_time:.2f}",
            'Inf Time_Raw': avg_inference_time,
            'Inf/s': f"{inferences_per_second:.0f}",
            'Inf/s_Raw': inferences_per_second,
            'Tested': tested_count,
            'Failed_Count': len(failed_predictions),
            'Split': split,
            'Same_Split_As_Training': {True: 'yes', False: 'no', None: ''}[details['same_split']],
            'Float32_Exact': float32.get('exact'),
            'Float32_Within_Tenth': float32.get('within_tenth'),
            'Float32_Failed_Inferences': float32.get('failed'),
            'Uint8_Exact': uint8.get('exact'),
            'Uint8_Within_Tenth': uint8.get('within_tenth'),
            'Uint8_Failed_Inferences': uint8.get('failed'),
        })

        if debug:
            print(f"✅ Completed: {model_info['directory']}/{model_info['name']} - Float32 Accuracy: {float32_accuracy:.3f}")

    # Handle failed predictions
    if list_failed and all_failed_predictions:
        generate_failed_predictions_csv(all_failed_predictions, output_dir)
    if save_failed and all_failed_predictions:
        save_failed_images(all_failed_predictions, output_dir)

    # Sort by float32 accuracy descending
    results.sort(key=lambda x: x['Float32_Accuracy_Raw'], reverse=True)

    # Print summary table
    print(f"\n{'='*80}")
    print(f"SUMMARY RESULTS")
    if subfolder:
        print(f"SUBFOLDER: {subfolder}")
    if split == 'test':
        print(f"DATASETS: held-out test images only")
    elif use_all_datasets or num_test_images == 0:
        print(f"DATASETS: ALL available images, training images included (use --split test for a fair score)")
    else:
        print(f"DATASETS: {num_test_images} sampled images")
    print(f"MODELS: {'Quantized only' if quantized_only else 'All models'}")
    if exclude_model:
        excl_str = ", ".join(exclude_model) if not isinstance(exclude_model, str) else exclude_model
        print(f"EXCLUDED MODELS: {excl_str}")
    if list_failed or save_failed:
        print(f"FAILED PREDICTIONS: {len(all_failed_predictions)} total across all models")
    print(f"{'='*80}")

    if simulate_esp32:
        headers = ['Directory', 'Model', 'Type', 'Params', 'Size', 'Float32',
                    'RealOnly', 'Uint8', 'Gap', 'Inf/s', 'Images', 'Failed']
    else:
        headers = ['Directory', 'Model', 'Type', 'Params', 'Size', 'Float32',
                    'RealOnly', 'Inf/s', 'Images', 'Failed']
    table_data = []
    for result in results:
        row = [
            result['Directory'], result['Model'], result['Type'], result['Params'],
            result['Size (KB)'], f"{float(result['Float32_Accuracy']):.3f}",
            f"{float(result['Float32_Accuracy_RealOnly']):.3f}",
        ]
        if simulate_esp32:
            uint8_acc = float(result['Uint8_Accuracy'])
            gap = (float(result['Float32_Accuracy']) - uint8_acc) * 100
            row.append(f"{uint8_acc:.3f}")
            row.append(f"{gap:+.1f}%")
        row.extend([result['Inf/s'], result['Tested'], result['Failed_Count']])
        table_data.append(row)
    print(tabulate(table_data, headers=headers, tablefmt='simple_grid', stralign='right'))

    def percent(value):
        return '' if value is None else f"{value * 100:.2f}"

    print("\nExact accuracy and accuracy within one tenth (%). A failed inference is a wrong answer.")
    print(tabulate(
        [[r['Directory'], r['Model'], percent(r['Float32_Exact']), percent(r['Float32_Within_Tenth']),
          percent(r['Uint8_Exact']), percent(r['Uint8_Within_Tenth']),
          (r['Float32_Failed_Inferences'] or 0) + (r['Uint8_Failed_Inferences'] or 0)] for r in results],
        headers=['Directory', 'Model', 'Float32 exact', 'Float32 ±0.1', 'Uint8 exact', 'Uint8 ±0.1',
                 'Failed inferences'],
        tablefmt='simple_grid', stralign='right'))
    if split == 'test':
        unsure = [r['Directory'] for r in results if r['Same_Split_As_Training'] != 'yes']
        if unsure:
            print(f"\n⚠️  {len(unsure)} of {len(results)} models have no run.json with this same split. "
                  "They may have been trained on some of these images:")
            for name in unsure:
                print(f"   {name}")

    # Best models
    if results and results[0]['Float32_Accuracy_Raw'] > 0:
        best_accuracy = max(results, key=lambda x: x['Float32_Accuracy_Raw'])
        fastest_model = max(results, key=lambda x: x['Inf/s_Raw'])
        print(f"\n🏆 BEST BY FLOAT32 ACCURACY: {best_accuracy['Directory']}/{best_accuracy['Model']}")
        print(f"   Float32 Acc: {float(best_accuracy['Float32_Accuracy']):.3f}, Speed: {best_accuracy['Inf/s']} inf/s")
        if simulate_esp32:
            best_esp32 = max(results, key=lambda x: x['Uint8_Accuracy_Raw'])
            print(f"\n🔌 BEST UINT8 (ESP32-SIM): {best_esp32['Directory']}/{best_esp32['Model']}")
        print(f"⚡ FASTEST MODEL: {fastest_model['Directory']}/{fastest_model['Model']}")

    # Generate graphs
    graph_paths = generate_comparison_graphs(results, quantized_only=quantized_only,
                                              use_all_datasets=use_all_datasets,
                                              output_dir=output_dir,
                                              simulate_esp32=simulate_esp32)

    # Save CSV
    csv_path = save_results_to_csv(results, quantized_only=quantized_only,
                                    use_all_images=use_all_datasets,
                                    test_images_count=num_test_images,
                                    output_dir=output_dir, update_csv=update_csv)

    # Generate markdown report
    if csv_path and graph_paths:
        markdown_path = generate_markdown_report(csv_path, graph_paths, results,
                                                  quantized_only=quantized_only,
                                                  use_all_datasets=use_all_datasets,
                                                  test_images_count=num_test_images,
                                                  output_dir=output_dir,
                                                  simulate_esp32=simulate_esp32)
        print(f"📄 Comprehensive markdown report generated: {markdown_path}")

    # Confusion matrix
    if all_predictions:
        print(f"\n🔢 Generating confusion matrix from {len(all_predictions)} predictions...")
        generate_confusion_matrix(all_predictions, output_dir=output_dir)

    return results, all_failed_predictions


# ── CSV and Reports ───────────────────────────────────────────────────────

# *_Accuracy follows --tolerance; these are exact counts, see accuracy_summary()
EXACT_COLUMNS = ['Split', 'Same_Split_As_Training',
                 'Float32_Exact', 'Float32_Within_Tenth', 'Float32_Failed_Inferences',
                 'Uint8_Exact', 'Uint8_Within_Tenth', 'Uint8_Failed_Inferences']


def save_results_to_csv(results, quantized_only=True, use_all_images=True,
                        test_images_count=0, output_dir=None, update_csv=False):
    """Save FULL results to CSV file with all information."""
    if output_dir is None:
        output_dir = params.OUTPUT_DIR

    results_dir = os.path.join(output_dir, "test_results")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, "model_comparison.csv")

    csv_data = []
    for result in results:
        params_str = result['Params']
        if 'M' in params_str:
            params_count = float(params_str.replace('M', '')) * 1_000_000
        elif 'K' in params_str:
            params_count = float(params_str.replace('K', '')) * 1_000
        else:
            params_count = float(params_str)

        csv_data.append({
            'Model': result['Model'],
            'Directory': result['Directory'],
            'Type': result['Type'],
            'Parameters': int(params_count),
            'Size_KB': float(result['Size (KB)']),
            'Float32_Accuracy': float(result['Float32_Accuracy']),
            'Float32_Accuracy_RealOnly': float(result.get('Float32_Accuracy_RealOnly', 0.0)),
            'Uint8_Accuracy': float(result.get('Uint8_Accuracy', 0.0)),
            'Inference_Time_ms': float(result['Inf Time (ms)']),
            'Inferences_per_second': float(result['Inf/s']),
            'Tested_Images': result['Tested'],
            **{column: result.get(column) for column in EXACT_COLUMNS},
        })

    # Update logic - merge with existing CSV
    if update_csv and os.path.exists(csv_path):
        try:
            existing_data = []
            with open(csv_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                existing_data = list(reader)
            data_map = {(row['Directory'], row['Model']): row for row in existing_data}
            for new_row in csv_data:
                key = (new_row['Directory'], new_row['Model'])
                data_map[key] = {k: str(v) for k, v in new_row.items()}
            csv_data = list(data_map.values())
            print(f"🔄 Appended/Updated {len(results)} models into existing CSV (total: {len(csv_data)})")
        except Exception as e:
            print(f"⚠️  Could not update existing CSV: {e}. Falling back to overwrite.")

    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['Model', 'Directory', 'Type', 'Parameters', 'Size_KB',
                      'Float32_Accuracy', 'Float32_Accuracy_RealOnly', 'Uint8_Accuracy',
                      'Inference_Time_ms', 'Inferences_per_second', 'Tested_Images', *EXACT_COLUMNS]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_data:
            writer.writerow(row)

    print(f"💾 Full results saved to: {csv_path}")
    return csv_path


# ── IoT Model Analysis ────────────────────────────────────────────────────

def calculate_best_iot_model(df, accuracy_weight=0.5, size_weight=0.3, speed_weight=0.2):
    """Dynamically calculate the best IoT model based on weighted criteria.

    Works with CSV data that has Float32_Accuracy, Uint8_Accuracy columns.
    Uses Float32_Accuracy for the base accuracy metric.
    """
    df = df.copy()
    df = df[(df['Float32_Accuracy'] > 0) & (df['Inferences_per_second'] > 0) & (df['Size_KB'] > 0)].copy()

    if df.empty:
        return {
            'best_overall': None, 'best_accuracy_small': None,
            'best_speed_small': None, 'smallest_adequate': None,
            'all_scores': pd.DataFrame(columns=['Model', 'Float32_Accuracy', 'Size_KB',
                                                  'Inferences_per_second', 'iot_score',
                                                  'accuracy_per_kb']),
            'weights_used': {'accuracy': accuracy_weight, 'size': size_weight, 'speed': speed_weight},
        }

    df['accuracy_norm'] = df['Float32_Accuracy'] / df['Float32_Accuracy'].max()
    df['size_norm'] = (1 / df['Size_KB']) / (1 / df['Size_KB']).max()
    df['speed_norm'] = df['Inferences_per_second'] / df['Inferences_per_second'].max()
    df['iot_score'] = (df['accuracy_norm'] * accuracy_weight +
                       df['size_norm'] * size_weight +
                       df['speed_norm'] * speed_weight)
    best_iot_model = df.loc[df['iot_score'].idxmax()]
    df['accuracy_per_kb'] = df['Float32_Accuracy'] / df['Size_KB']
    if 'Parameters' in df.columns:
        df['accuracy_per_param'] = df['Float32_Accuracy'] / df['Parameters']
    else:
        df['accuracy_per_param'] = 0

    small_models = df[df['Size_KB'] <= 100]
    accurate_models = df[df['Float32_Accuracy'] >= 0.90]
    best_accuracy_small = small_models.loc[small_models['Float32_Accuracy'].idxmax()] if not small_models.empty else df.loc[df['Size_KB'].idxmin()]
    best_speed_small = small_models.loc[small_models['Inferences_per_second'].idxmax()] if not small_models.empty else df.loc[df['Inferences_per_second'].idxmax()]
    smallest_adequate = accurate_models.loc[accurate_models['Size_KB'].idxmin()] if not accurate_models.empty else df.loc[df['Float32_Accuracy'].idxmax()]

    result_columns = ['Model', 'Float32_Accuracy', 'Size_KB', 'Inferences_per_second', 'iot_score', 'accuracy_per_kb']
    if 'Parameters' in df.columns:
        result_columns.append('Parameters')
    if 'accuracy_per_param' in df.columns:
        result_columns.append('accuracy_per_param')

    return {
        'best_overall': best_iot_model, 'best_accuracy_small': best_accuracy_small,
        'best_speed_small': best_speed_small, 'smallest_adequate': smallest_adequate,
        'all_scores': df[result_columns].sort_values('iot_score', ascending=False),
        'weights_used': {'accuracy': accuracy_weight, 'size': size_weight, 'speed': speed_weight},
    }


def generate_iot_recommendation_section(f, df):
    """Generate dynamic IoT recommendations section."""
    if len(df) <= 1:
        f.write("## 💡 IoT-Specific Recommendations\n\n")
        f.write("*Not enough models for comparative IoT analysis*\n\n")
        return

    analysis = calculate_best_iot_model(df)
    df_with_scores = analysis['all_scores']

    if df_with_scores.empty:
        f.write("## 💡 IoT-Specific Recommendations\n\n")
        f.write("*No models with valid metrics for comparative IoT analysis after filtering.*\n\n")
        return

    best_model = analysis['best_overall']
    best_accuracy_small = analysis['best_accuracy_small']
    best_speed_small = analysis['best_speed_small']
    smallest_adequate = analysis['smallest_adequate']

    f.write("## 💡 IoT-Specific Recommendations\n\n")
    f.write("### 🏆 Dynamic IoT Model Selection\n\n")
    f.write("#### 🎯 Best Overall for ESP32\n")
    f.write(f"- **Model**: **{best_model['Model']}**\n")
    f.write(f"- **IoT Score**: {best_model['iot_score']:.3f}\n")
    f.write(f"- **Float32 Accuracy**: {best_model['Float32_Accuracy']:.3f}\n")
    f.write(f"- **Size**: {best_model['Size_KB']:.1f} KB\n")
    f.write(f"- **Speed**: {best_model['Inferences_per_second']:.0f} inf/s\n")
    accuracy_per_kb = best_model.get('accuracy_per_kb', best_model['Float32_Accuracy'] / best_model['Size_KB'])
    f.write(f"- **Efficiency**: {accuracy_per_kb:.4f} accuracy per KB\n\n")

    f.write("#### 📊 IoT Model Comparison (Under 100KB)\n")
    f.write("| Model | Float32 Acc | Size | Speed | IoT Score | Use Case |\n")
    f.write("|-------|-------------|------|-------|-----------|----------|\n")
    small_models = df_with_scores[df_with_scores['Size_KB'] <= 100].nlargest(5, 'iot_score')
    if small_models.empty:
        f.write("| *No models under 100KB* | - | - | - | - | - |\n")
    else:
        for _, model in small_models.iterrows():
            use_case = "Alternative"
            if best_model is not None and model['Model'] == best_model['Model']:
                use_case = "🏆 **BEST BALANCED**"
            elif best_accuracy_small is not None and model['Model'] == best_accuracy_small['Model']:
                use_case = "🎯 Best Accuracy"
            elif best_speed_small is not None and model['Model'] == best_speed_small['Model']:
                use_case = "⚡ Fastest"
            elif smallest_adequate is not None and model['Model'] == smallest_adequate['Model']:
                use_case = "💾 Smallest Adequate"
            f.write(f"| {model['Model']} | {model['Float32_Accuracy']:.3f} | {model['Size_KB']:.1f}KB | "
                    f"{model['Inferences_per_second']:.0f}/s | {model['iot_score']:.3f} | {use_case} |\n")

    f.write("\n")
    f.write("#### 🔧 Alternative IoT Scenarios\n\n")
    if best_accuracy_small is not None:
        f.write(f"**For Accuracy-Critical IoT:** Choice: {best_accuracy_small['Model']}, "
                f"Float32 Acc: {best_accuracy_small['Float32_Accuracy']:.3f}, "
                f"Trade-off: {best_accuracy_small['Size_KB']:.1f}KB\n\n")
    if best_speed_small is not None:
        f.write(f"**For Speed-Critical IoT:** Choice: {best_speed_small['Model']}, "
                f"Speed: {best_speed_small['Inferences_per_second']:.0f} inf/s, "
                f"Trade-off: {best_speed_small['Float32_Accuracy']:.3f} accuracy\n\n")
    if smallest_adequate is not None:
        f.write(f"**For Memory-Constrained IoT:** Choice: {smallest_adequate['Model']}, "
                f"Size: {smallest_adequate['Size_KB']:.1f}KB, "
                f"Trade-off: {smallest_adequate['Float32_Accuracy']:.3f} accuracy\n\n")


HARDWARE_TIMINGS_CSV = os.path.join(os.path.dirname(__file__), "hardware_timings.csv")


def measured_timings(df):
    """Board inference times for the models in df.

    Returns the boards that have at least one time, and {df index: {board: ms}}.
    A time belongs to a model when its architecture, class count and color mode
    match the start of the model's directory name.
    """
    timings = {index: {} for index in df.index}
    boards = []
    if 'Directory' not in df.columns or not os.path.exists(HARDWARE_TIMINGS_CSV):
        return boards, timings

    with open(HARDWARE_TIMINGS_CSV, newline='', encoding='utf-8') as f:
        for entry in csv.DictReader(f):
            prefix = f"{entry['Architecture']}_{entry['Classes']}cls_{entry['Color']}_"
            for index, directory in df['Directory'].items():
                if str(directory).startswith(prefix):
                    timings[index][entry['Board']] = entry['Inference_Time_ms']
                    if entry['Board'] not in boards:
                        boards.append(entry['Board'])
    return sorted(boards), timings


def generate_markdown_report(csv_path, graph_paths, results, quantized_only=True,
                             use_all_datasets=True, test_images_count=0,
                             output_dir=None, simulate_esp32=False):
    """Generate a comprehensive Markdown report from CSV results and graphs."""
    if output_dir is None:
        output_dir = params.OUTPUT_DIR

    df = pd.read_csv(csv_path)
    reports_dir = os.path.join(output_dir, "test_results")
    os.makedirs(reports_dir, exist_ok=True)

    report_path = os.path.join(reports_dir, "readme.md")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Digit Recognition Benchmark Report\n\n")

        # ESP32 Section
        if simulate_esp32 and 'Uint8_Accuracy' in df.columns:
            f.write("## 🔌 ESP32 Hardware Simulation\n\n")
            f.write("> **What this is**: Each model was tested on both float32 (PC) and uint8 (ESP32-sim) "
                    "inference. Models with a smaller gap between Float32 and Uint8 accuracy "
                    "are more robust for real hardware deployment.\n\n")
            f.write("| Model | Float32 Acc | Uint8 (ESP32) | Gap | Verdict |\n")
            f.write("|-------|-------------|---------------|-----|---------|\n")
            uint8_df = df[df['Uint8_Accuracy'] > 0].sort_values('Uint8_Accuracy', ascending=False)
            for _, row in uint8_df.iterrows():
                gap = (row['Float32_Accuracy'] - row['Uint8_Accuracy']) * 100
                if gap < 0.5: verdict = "✅ Excellent (robust)"
                elif gap < 1.5: verdict = "⚠️ Good (minor loss)"
                elif gap < 3.0: verdict = "⚠️ Moderate loss"
                else: verdict = "❌ Significant loss"
                f.write(f"| {row['Model']} | {row['Float32_Accuracy']:.3f} | {row['Uint8_Accuracy']:.3f} | "
                        f"{gap:+.1f}% | {verdict} |\n")
            f.write("\n")
            quant_suffix = "quantized" if quantized_only else "all"
            dataset_suffix = "full" if use_all_datasets else "sampled"
            f.write("### 📊 ESP32 Simulation Graphs\n\n")
            f.write(f"![PC vs ESP32 Accuracy](graphs/esp32/pc_vs_esp32_accuracy_{quant_suffix}_{dataset_suffix}.png)\n\n")
            f.write(f"![ESP32 Accuracy Gap](graphs/esp32/esp32_accuracy_gap_{quant_suffix}_{dataset_suffix}.png)\n\n")
            f.write(f"![ESP32 Accuracy vs Size](graphs/esp32/esp32_accuracy_vs_size_{quant_suffix}_{dataset_suffix}.png)\n\n")
            f.write("---\n\n")

        # Executive Summary
        f.write("## 📊 Executive Summary\n\n")
        iot_analysis = calculate_best_iot_model(df)
        if iot_analysis['best_overall'] is not None:
            best_iot = iot_analysis['best_overall']
            best_accuracy = df.loc[df['Float32_Accuracy'].idxmax()]
            fastest = df.loc[df['Inferences_per_second'].idxmax()]
            smallest = df.loc[df['Size_KB'].idxmin()]
            f.write(f"- **Test Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- **Models Tested**: {len(df)} {'quantized' if quantized_only else 'all'} models\n")
            f.write(f"- **Best IoT Model**: **{best_iot['Model']}** ({best_iot['Size_KB']:.1f}KB, "
                    f"{best_iot['Float32_Accuracy']:.3f} acc, {best_iot['Inferences_per_second']:.0f} inf/s)\n")
            f.write(f"- **Best Float32 Accuracy**: **{best_accuracy['Model']}** ({best_accuracy['Float32_Accuracy']:.3f})\n")
            f.write(f"- **Fastest Model**: **{fastest['Model']}** ({fastest['Inferences_per_second']:.0f} inf/s)\n")
            f.write(f"- **Smallest Model**: **{smallest['Model']}** ({smallest['Size_KB']:.1f} KB)\n\n")
        else:
            f.write(f"- **Test Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- **Models Tested**: {len(df)} models\n")
            f.write("- *No models with valid metrics for comparative analysis.*\n\n")

        f.write("## 📈 Performance vs Size\n\n")
        quant_suffix = "quantized" if quantized_only else "all"
        dataset_suffix = "full" if use_all_datasets else "sampled"
        f.write(f"![Accuracy vs Size](graphs/accuracy_vs_size_{quant_suffix}_{dataset_suffix}.png)\n\n")

        # Detailed Results
        f.write("## 📋 Detailed Results\n\n")
        scored_df = iot_analysis['all_scores']
        boards, timings = measured_timings(df.loc[scored_df.index])
        f.write("| Model | Size (KB) | Float32 Acc | Inf/s | Parameters | IoT Score |"
                + "".join(f" {board} (ms) |" for board in boards) + "\n")
        f.write("|-------|-----------|-------------|-------|------------|-----------|"
                + "".join("---|" for _ in boards) + "\n")
        for index, row in scored_df.iterrows():
            parameters = row.get('Parameters', 'N/A')
            f.write(f"| {row['Model']} | {row['Size_KB']:.1f} | {row['Float32_Accuracy']:.3f} | "
                    f"{row['Inferences_per_second']:.0f} | {parameters} | {row['iot_score']:.3f} |"
                    + "".join(f" {timings[index].get(board, '—')} |" for board in boards) + "\n")
        f.write("\n")
        if boards:
            f.write("The board columns are inference times measured on real hardware "
                    "(`benchmark/hardware_timings.csv`); — means not measured. "
                    "Inf/s is measured on the PC and the IoT Score does not use the board times.\n\n")

        generate_iot_recommendation_section(f, df)
        f.write("---\n")
        f.write("*Report generated automatically by Digit Recognition Benchmarking Tool*\n")

    print(f"📄 Markdown report generated: {report_path}")
    return report_path


# ── Image / CSV Export Helpers ────────────────────────────────────────────

def save_failed_images(failed_predictions, output_dir):
    """Save failed prediction images to directory for manual review."""
    failed_dir = os.path.join(output_dir, "failed-predictions")
    os.makedirs(failed_dir, exist_ok=True)

    saved_count = 0
    for failure in failed_predictions:
        try:
            image_data = failure['image']
            true_label = failure['true_label']
            predicted_label = failure['predicted_label']
            confidence = failure['confidence']
            original_fname = failure.get('original_fname', 'unknown')

            filename = f"{original_fname}_{predicted_label:.1f}_conf_{confidence:.3f}.jpg"
            filepath = os.path.join(failed_dir, filename)
            if os.path.exists(filepath):
                filename = f"{original_fname}_{predicted_label:.1f}_conf_{confidence:.3f}_{random.randint(100, 999)}.jpg"
                filepath = os.path.join(failed_dir, filename)

            if isinstance(image_data, np.ndarray):
                if len(image_data.shape) == 3 and image_data.shape[2] == 3:
                    img = Image.fromarray(image_data.astype(np.uint8))
                elif len(image_data.shape) == 2 or (len(image_data.shape) == 3 and image_data.shape[2] == 1):
                    if len(image_data.shape) == 3:
                        image_data = image_data.squeeze()
                    img = Image.fromarray(image_data.astype(np.uint8))
                img.save(filepath)
                saved_count += 1
            elif isinstance(image_data, str) and os.path.exists(image_data):
                shutil.copy2(image_data, filepath)
                saved_count += 1
        except Exception as e:
            logger.warning(f"Could not save failed image: {e}")
            continue

    print(f"💾 Saved {saved_count} failed images to: {failed_dir}")
    return failed_dir


def generate_failed_predictions_csv(failed_predictions, output_dir):
    """Generate CSV file with details of failed predictions."""
    if not failed_predictions:
        print("No failed predictions to save.")
        return None

    results_dir = os.path.join(output_dir, "test_results")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, "failed_predictions.csv")

    csv_data = []
    for i, failure in enumerate(failed_predictions):
        row = {
            'index': i,
            'true_label': failure['true_label'],
            'predicted_label': failure['predicted_label'],
            'confidence': f"{failure['confidence']:.4f}",
            'model': failure.get('model', 'unknown'),
            'model_directory': failure.get('model_directory', 'unknown'),
            'image_source': failure.get('image_source', 'unknown'),
        }
        csv_data.append(row)

    df = pd.DataFrame(csv_data)
    df.to_csv(csv_path, index=False)

    print(f"📊 Failed predictions CSV saved to: {csv_path}")
    print(f"   Total failed predictions: {len(failed_predictions)}")
    if len(failed_predictions) > 0:
        print("\nFailed predictions by true label:")
        failed_by_label = df.groupby('true_label').size()
        for label, count in failed_by_label.items():
            print(f"  Label {label}: {count} failures")
    return csv_path


def test_single_model(model_path, num_test_images=0, debug=False,
                      use_all_datasets=True, list_failed=False,
                      save_failed=False, output_dir=None,
                      override_classes=None, override_color=None,
                      tolerance=0.1, split='all'):
    """Test a single model and optionally collect failed predictions."""
    from .data import configure_parameters_for_model

    configure_parameters_for_model(os.path.basename(model_path),
                                   override_classes=override_classes,
                                   override_color=override_color)
    output_dir = output_dir or params.OUTPUT_DIR
    results_dir = params.OUTPUT_DIR
    predictions_path = None
    if split == 'test':
        output_dir, results_dir = held_out_dir(output_dir), held_out_dir(results_dir)
        predictions_path = os.path.join(output_dir, "predictions", os.path.basename(model_path) + ".npz")

    print(f"Testing model: {os.path.basename(model_path)}")
    (accuracy, total_tested, avg_inference_time, inferences_per_second, failed_predictions,
     all_predictions_lite, _, _, _, _, details) = test_model_on_dataset(
        model_path, num_test_images=num_test_images, debug=debug,
        use_all_datasets=use_all_datasets, tolerance=tolerance,
        split=split, predictions_path=predictions_path)
    if total_tested == 0:
        print("❌ No test data available, or the model could not be loaded")
        return

    print(f"\n{'='*50}")
    print(f"RESULTS for {os.path.basename(model_path)}")
    print(f"{'='*50}")
    print(f"Images: {total_tested} ({'held-out test images' if split == 'test' else 'training images included'})")
    print(f"Accuracy (tolerance {tolerance}): {accuracy:.4f}")
    summary = details['uint8'] or details['float32']
    print(f"Exact accuracy: {summary['exact']:.4f}")
    print(f"Within one tenth: {summary['within_tenth']:.4f}")
    print(f"Failed inferences: {summary['failed']}")
    if split == 'test' and not details['same_split']:
        print("⚠️  No run.json with this same split: the model may have been trained on some of these images")
    print(f"Wrong predictions: {len(failed_predictions)}")
    print(f"Average inference time: {avg_inference_time:.2f} ms")
    print(f"Inferences per second: {inferences_per_second:.0f}")

    if list_failed and failed_predictions:
        generate_failed_predictions_csv(failed_predictions, output_dir)
    if save_failed and failed_predictions:
        save_failed_images(failed_predictions, output_dir)

    if all_predictions_lite:
        generate_confusion_matrix(all_predictions_lite, output_dir=results_dir)

    return accuracy, total_tested, avg_inference_time, inferences_per_second, failed_predictions, all_predictions_lite