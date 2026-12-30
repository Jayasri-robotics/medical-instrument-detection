# Medical Object Detection and Surgical Instrument Tracking

Student project (software demo, not for clinical use) with two separate YOLO11n models:

1. **PPE detection**: Coverall, Gloves, Goggles, Mask
2. **Surgical instrument detection** in gastrointestinal endoscopy, with path tracking and a notch filter

## Results

### Instrument model (Kvasir-Instrument, test split, 118 images)
| mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|
| 96.1% | 85.3% | 97.5% | 91.1% |

### PPE model (test split, 221 images)
| Class | mAP50 | Recall |
|---|---|---|
| All | 82.7% | 76.2% |
| Coverall | 92.4% | 87.7% |
| Goggles | 86.3% | 84.3% |
| Mask | 82.6% | 76.2% |
| Gloves | 69.7% | 56.6% |

### Notch filter (synthetic test)
A known 8 Hz shake was added to a moving still image. The 8 Hz notch filter removed almost all of it.
This checks the pipeline only. It is not evidence of tremor reduction in surgery.

![Raw and filtered path](filter_plot.png)

### External video
On a clip from a published polypectomy video, a box was found in 312 of 360 frames of a 12 s segment.
There are no ground-truth labels for this video, so this is not an accuracy figure.

## Limitations
- False detections on parts of the external video (limited generalisation)
- Gloves are often missed by the PPE model
- The box centre is not the tool tip, and image motion includes camera motion
- 2D only, offline processing

## Run
```
pip install -r requirements.txt
python make_test_video.py kvasir-instrument.zip        # saves candidates.jpg
python make_test_video.py kvasir-instrument.zip 5      # saves endo.mp4
python track_instrument.py endo.mp4                    # tracked.mp4, path.csv
python plot_path.py                                    # filter_plot.png
python find_tool.py your_video.mp4                     # found.jpg
```
The scripts expect the trained weights at `models/instrument_best.pt` (not included).
`train_instrument.py` shows how they were trained.

## Data and credits
- [Kvasir-Instrument](https://datasets.simula.no/kvasir-instrument/) (research and education use). Jha et al.,
  "Kvasir-Instrument: Diagnostic and Therapeutic Tool Segmentation Dataset in Gastrointestinal Endoscopy", MMM 2021.
- [Medical PPE dataset on Roboflow](https://universe.roboflow.com/cppe-nxmvw/medical-ppe-o6ot6/dataset/3) (CC BY 4.0)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- External test video: [PMC6004032](https://pmc.ncbi.nlm.nih.gov/articles/PMC6004032/) (CC BY-NC-ND 4.0, not redistributed here)

Built with help from an AI coding assistant.
