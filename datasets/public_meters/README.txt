72,287 single wheels, 20 x 32 RGB, cut from ten public or shared meter sets in D:\meternet\data\digits
(built 2026-12-29 from the output of D:\meternet\tools\export_wheels.py). Whole digits only: no labels_100.

Sets: d1_640x480, d3_1024x1024, d5_640x640, d7, digital_meter_water, lquintero07, pwa.v1i.tensorflow,
water-meter-detection.v1i.tensorflow (Roboflow, CC BY 4.0 or MIT), badger55 (CC BY 4.0), WMeter5K (no licence stated).
Left out because they are already in datasets/: dryad_wordwheel, scut_wmn, UFPR-AMR.

One version of each Roboflow photo, chosen by its original name; pixel-identical wheels once.
Wheels that three 10-class teachers (v16, v43, v46) all read as the same other digit were left out,
so the scores of those models on this set are too high. Some wrong labels remain.

File name: <digit>.0_pub<group>_p<photo>_w<wheel>.png. The ".0" is not a measured tenth.
A group stays on one side of the train/validation/test split: one photo, near-identical photos,
or one day of badger55 (a single meter and camera, so its days still look alike).
source.csv gives the set and picture of each file.
