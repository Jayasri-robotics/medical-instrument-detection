# Surgical Instrument Tracking and PPE Detection

Student project (software demo, not for clinical use). The main part detects a surgical instrument in
gastrointestinal endoscopy, tracks its path and applies a notch filter. A separate second model detects PPE.

## Instrument tracking

![Raw and filtered instrument tracking side by side](tracking_demo.gif)

*Synthetic test video made from a Kvasir-Instrument test image. Left: raw path (red). Right: filtered path (green).
Blue box: detection.*

**Pipeline:** video frame → YOLO11n detection → box centre → 8 Hz notch filter → `tracked.mp4` and `path.csv`

### Test results
| Test | Result |
|---|---|
| Detection, Kvasir-Instrument test split (118 images) | 96.1% mAP50, 85.3% mAP50-95, 97.5% precision, 91.1% recall |
| Synthetic video (moving still image with a known 8 Hz shake) | Box in 300 of 300 frames |
| Notch filter on that synthetic video | Removed almost all of the added 8 Hz shake |
| Published polypectomy video, 12 s segment | Box in 312 of 360 frames |

The synthetic test checks the pipeline only. It is not evidence of tremor reduction in surgery.
The external video has no ground-truth labels, so its frame count is not an accuracy figure.
False detections were seen in other parts of that video.

![Raw and filtered path](filter_plot.png)

## PPE detection
YOLO11s, classes: Coverall, Gloves, Goggles, Mask.

### Same test split for old and new model (221 images, 532 objects)
The first YOLO11n model was replaced by a YOLO11s model trained for 100 epochs on a Colab T4 GPU.

| Class | mAP50 old | mAP50 new | Recall old | Recall new |
|---|---|---|---|---|
| All | 82.7% | **87.7%** | 76.2% | **84.9%** |
| Coverall | 92.4% | 92.0% | 87.7% | 92.1% |
| Goggles | 86.3% | 91.3% | 84.3% | 88.6% |
| Mask | 82.6% | 87.0% | 76.2% | 85.5% |
| Gloves | 69.7% | 80.3% | 56.6% | 73.4% |

New model overall: mAP50-95 57.4%, precision 86.9%.

Example outputs (confidence 0.4). In the first, one purple glove is missed.

<img src="ppe_demo_1.jpg" width="360" alt="PPE detection on three coveralls"> <img src="ppe_demo_2.jpg" width="360" alt="PPE detection on a blue suit">

Images are from the Roboflow dataset credited below, with detection boxes added.

## Limitations
- False detections on parts of the external video (limited generalisation)
- The PPE model still misses some gloves and can give false boxes (for example, a bag detected as a glove)
- PPE was checked on dataset images only, not on live hospital video
- The box centre is not the tool tip, and image motion includes camera motion
- 2D only, offline processing

## Run
```
pip install -r requirements.txt
python make_test_video.py kvasir-instrument.zip        # saves candidates.jpg
python make_test_video.py kvasir-instrument.zip 5      # saves endo.mp4
python track_instrument.py endo.mp4                    # tracked.mp4, path.csv
python plot_path.py                                    # filter_plot.png
python make_gif.py                                     # tracking_demo.gif
python find_tool.py your_video.mp4                     # found.jpg
```
The scripts expect the trained weights at `models/instrument_best.pt` (not included).
`train_instrument.py` and `train_ppe.py` show how the models were trained.

PPE detection on your own images (weights at `models/ppe_best.pt`, not included):
```
yolo predict model=models/ppe_best.pt source=your_images conf=0.4
```

## Data and credits
- [Kvasir-Instrument](https://datasets.simula.no/kvasir-instrument/) (research and education use). Jha et al.,
  "Kvasir-Instrument: Diagnostic and Therapeutic Tool Segmentation Dataset in Gastrointestinal Endoscopy", MMM 2021.
- [Medical PPE dataset on Roboflow](https://universe.roboflow.com/cppe-nxmvw/medical-ppe-o6ot6/dataset/3) (CC BY 4.0)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- External test video: [PMC6004032](https://pmc.ncbi.nlm.nih.gov/articles/PMC6004032/) (CC BY-NC-ND 4.0, not redistributed here)

Built with help from an AI coding assistant.

## Author
Jayasri, B.E. Robotics and Automation student
