# Dataset licences

Checked 2026-12-30. The Apache-2.0 licence of this repository ([license.md](../license.md)) covers the code.
It does **not** relicense the images: each set keeps the licence of its source.

## Real images

| Folder | Source | Licence | Recorded in |
|---|---|---|---|
| `Tenth-of-step-of-a-meter-digit` | haverland, [archived repository](https://web.archive.org/web/20260418144420/https://github.com/haverland/Tenth-of-step-of-a-meter-digit) (the original is offline) | Apache-2.0 | archived page, 2026-04-18 |
| `GWF_watermeter` | the author of this repository | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), credit `nliaudat` | author |
| `real_integra`, `real_integra_bad_predictions` | the author's own meter | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), credit `nliaudat` | author |
| `dryad_wordwheel` | [doi:10.5061/dryad.7d7wm3860](https://datadryad.org/dataset/doi:10.5061/dryad.7d7wm3860) | CC0 | [Dryad terms](https://datadryad.org/terms); the record page does not state it |
| `scut_wmn` | [SCUT-WMN](https://github.com/HCIILAB/Water-Meter-Number-DataSet) | **non-commercial research only** | source README |
| `ufpr_amr` | [UFPR-AMR](https://web.inf.ufpr.br/vri/?p=1566) | **non-commercial research only** | `ufpr_amr/README.txt` |
| `public_meters` | ten sets, see below | mixed | |
| `failed_predictions_10`, `failed_predictions_100` | misread images collected from the sources | that of each image's source | not traced |

`Tenth-of-step-of-a-meter-digit`: the folders were flattened, files judged invalid were removed and
label files were added. The source README says its images also come from
[jomjol's collection](https://github.com/jomjol/neural-network-autotrain-digital-counter/tree/main/ziffer_raw)
and other contributors. The terms of those have not been checked. A copy of Apache-2.0 is in
[license.md](../license.md).

## `public_meters`

Single wheels cut from each picture, 20 x 32 (see `public_meters/README.txt`; `source.csv` gives the set of each file).

| Set | Wheels | Source | Licence |
|---|---|---|---|
| `d1_640x480` | 30,637 | [dataset5](https://universe.roboflow.com/new-workspace-2wuu1/dataset5-6kpye) | CC BY 4.0 |
| `d3_1024x1024` | 4,638 | [OCR_V3](https://universe.roboflow.com/ocr-gjplg/ocr_v3) | CC BY 4.0 |
| `d5_640x640` | 3,307 | [water-meter-detection](https://universe.roboflow.com/thanhdatrobot/water-meter-detection-qtykq) | CC BY 4.0 |
| `d7` | 3,254 | [utility-meter-reading](https://universe.roboflow.com/iitcnr/utility-meter-reading-dataset-for-automatic-reading-yolo) | CC BY 4.0 |
| `pwa.v1i.tensorflow` | 708 | [pwa](https://universe.roboflow.com/pwa/pwa) | CC BY 4.0 |
| `water-meter-detection.v1i.tensorflow` | 4,682 | [water-meter-detection](https://universe.roboflow.com/trung17/water-meter-detection-acmux-jxuls) | CC BY 4.0 |
| `digital_meter_water` | 13,043 | [digital-meter-water](https://universe.roboflow.com/seeed-studio-dbk14/digital-meter-water) | MIT |
| `lquintero07` | 2,027 | [water-meter-test](https://universe.roboflow.com/lquintero07/water-meter-test) | MIT |
| `badger55` | 4,607 | [badger-55-watermeter](https://huggingface.co/datasets/S3CUR/badger-55-watermeter) | CC BY 4.0 |
| `WMeter5K` | 5,384 | [WMeter-Reader](https://github.com/ZZZHANG-jx/WMeter-Reader) | **none stated** |

The Roboflow licences are those in the `README.dataset.txt` of each download. The MIT sets state no
copyright holder there; the Roboflow workspace in the link is the only name known.

## Synthetic images

The four `static_augmentation*` folders are modified copies of the real images, so each file keeps the
terms of its original. They include copies from the two non-commercial sets (10-class label files):

| Folder | Images | From `scut_wmn` | From `ufpr_amr` |
|---|---|---|---|
| `static_augmentation` | 72,000 | 7,593 | 2,813 |
| `static_augmentation_mixup` | 11,298 | 1,192 | 441 |
| `static_augmentation_off-centre` | 14,500 | 1,529 | 567 |
| `static_augmentation_blur` | 14,500 | 1,529 | 567 |

## Open points

- `scut_wmn` and `ufpr_amr`, and their augmented copies, are restricted to non-commercial research.
- `WMeter5K` grants no licence.
- Whether a model trained on these images inherits their restrictions is legally unsettled.
