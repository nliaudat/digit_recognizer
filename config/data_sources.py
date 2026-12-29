"""
config/data_sources.py — Data source definitions.

DATA_SOURCES is dynamically built based on NB_CLASSES so that label files
and dataset paths use the correct class count.

NOTE: Inline augmentation (USE_DATA_AUGMENTATION in config/augmentation.py) is
enabled with a probability gate (AUGMENTATION_PROBABILITY = 0.3). Only ~30% of
images per epoch go through the inline pipeline; the remaining 70% pass through
unchanged. This drastically reduces overhead while preserving epoch-to-epoch
re-randomization to prevent memorization of fixed static-augmented variants
(70k pre-computed images). The inline transforms (±3° rotation, ±3% shift) are
intentionally weaker than static counterparts (±5°, ±5%) since the static
dataset provides the heavy diversity.
"""

import sys

# Get NB_CLASSES from the parent config module (avoids circular import)
_config_mod = sys.modules.get('config')
if _config_mod is not None and hasattr(_config_mod, 'NB_CLASSES'):
    NB_CLASSES = _config_mod.NB_CLASSES
else:
    # Fallback: read from environment
    import os
    NB_CLASSES = int(os.environ.get("DIGIT_NB_CLASSES", "100"))
del _config_mod

# ---------------------------------------------------------------------------
# Data source weights — effective image counts, 10 classes (audited 2026-12-26)
#
# Dataset                        Raw     Weight   Effective   Category
# ------------------------------ ------- -------- ----------- --------------------
# Tenth-of-step-of-a-meter-digit  22 624   x 1.5    33 936     Real / baseline
# real_integra_bad_predictions     1 867   x 5.0     9 335     Real / own meter, corrected
# real_integra                     1 873   x 3.0     5 619     Real / own meter
# failed_predictions_10              977   x 5.0     4 885     Real / corrected
# static_augmentation             72 000   x 1.0    72 000     Synthetic
# static_augmentation_mixup       11 298   x 0.8     9 038     Synthetic
# GWF_watermeter                     832   x 4.0     3 328     Real
# dryad_wordwheel                 19 872   x 0.75   14 904     Real / other meters
# scut_wmn                        16 548   x 0.5     8 274     Real / other meters
# ufpr_amr                         6 131   x 0.5     3 065     Real / other meters
# public_meters                   72 287   x 0.5    36 143     Real / other meters
# ------------------------------ ------- -------- ----------- --------------------
# TOTAL (10 classes)                               200 527     about 40 % synthetic
#
# Weights below 1 take a random subset; no new source is repeated.
# 100 classes: the three public sets have no true tenth. Their labels_100 were
# predicted by the v37 teacher or read by eye, so they get lower weights
# (dryad x 0.5, scut x 0.25, ufpr x 0.5) and are 'train_only': never used for
# validation or test. The other sources keep their weights.
# ---------------------------------------------------------------------------
DATA_SOURCES = [
    {
        'name': 'Tenth-of-step-of-a-meter-digit',
        'type': 'label_file', 
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',
        'path': 'datasets/Tenth-of-step-of-a-meter-digit', 
        # 100 classes keeps 2.5: it has no new data to replace the repeats
        'weight': 1.5 if NB_CLASSES == 10 else 2.5,
    },
    {
        'name': 'real_integra_bad_predictions',
        'type': 'label_file', 
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',  
        'path': 'datasets/real_integra_bad_predictions', 
        'weight': 5.0,  # 1 867 raw → ~9 335 effective (Corrected hard cases, moderate weight)
    },
    {
        'name': 'real_integra',
        'type': 'label_file', 
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',  
        'path': 'datasets/real_integra', 
        'weight': 3.0,  # 1 873 raw → ~5 619 effective (Real data)
    },
    {
        'name': f'failed_predictions_{NB_CLASSES}',
        'type': 'label_file', 
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',  
        'path': f'datasets/failed_predictions_{NB_CLASSES}', 
        'weight': 5.0,  # corrected hard cases
    },
    {
        'name': 'static_augmentation',
        'type': 'label_file', 
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',  
        'path': 'datasets/static_augmentation', 
        'weight': 1.0,  # synthetic: full weight, diverse coverage
        'is_synthetic': True,
    },
    {
        'name': 'static_augmentation_mixup',
        'type': 'label_file', 
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',  
        'path': 'datasets/static_augmentation_mixup', 
        'weight': 0.8,  # synthetic mixup
        'is_synthetic': True,
    },
    {
        'name': f'GWF_watermeter',
        'type': 'label_file', 
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',  
        'path': f'datasets/GWF_watermeter', 
        'weight': 4.0,  # 832 raw → ~3 328 effective (Small real-world domain, moderate weight)
    },
]

# Public meter sets cut into single wheels.
DATA_SOURCES += [
    {
        'name': name,
        'type': 'label_file',
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',
        'path': f'datasets/{name}',
        'weight': weight_10 if NB_CLASSES == 10 else weight_100,
        **({} if NB_CLASSES == 10 else {'train_only': True}),
    }
    for name, weight_10, weight_100 in (
        ('dryad_wordwheel', 0.75, 0.5),  # some label noise remains
        ('scut_wmn', 0.5, 0.25),         # one utility's meters, many near-identical grey images
        ('ufpr_amr', 0.5, 0.5),          # electricity meters; non-commercial research licence
    )
]

# 72 287 wheels of ten public meter sets, one version of each photo (see its README.txt).
# Whole digits only, so 10 classes only.
if NB_CLASSES == 10:
    DATA_SOURCES.append({
        'name': 'public_meters',
        'type': 'label_file',
        'labels': 'labels_10_shuffle.txt',
        'path': 'datasets/public_meters',
        'weight': 0.5,  # many blurred wheels, some wrong labels
    })

# train.py uses them by default; --extra-source chooses others, or none.
# Made by datasets/tools/generate_offcentre_blur_datasets.py
EXTRA_SOURCES = [
    {
        'name': name,
        'type': 'label_file',
        'labels': f'labels_{NB_CLASSES}_shuffle.txt',
        'path': f'datasets/{name}',
        'weight': 1.0,
        'is_synthetic': True,
    }
    for name in ('static_augmentation_off-centre', 'static_augmentation_blur')
]
