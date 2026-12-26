# NeuroEye AI

Software-only research prototype for eye-image analysis, gaze experiments and a two-axis visual twin, using Python, OpenCV, PyTorch, MuJoCo and Streamlit.

Research only, not a medical device or physical controller. Live displacement is uncalibrated; eye-loss events are a blink proxy and can reflect tracking failure.

## Setup
Tested on Windows with Python 3.13.9 and CPU. Direct dependencies are pinned; transitive dependencies are not locked. In PowerShell from the project folder:

`python -m venv .venv`

`.\.venv\Scripts\python.exe -m pip install -r requirements.txt``

`.\.venv\Scripts\python.exe -m streamlit run app.py`

`.\.venv\Scripts\python.exe live.py` (camera demo; press Q to exit)

## Architecture
```mermaid
flowchart LR
A[Camera eye crop] --> B[Heuristic masks and displacement] --> C[Kalman filter] --> D[PID] --> E[MuJoCo twin]
F[MPIIGaze] --> G[Mean baseline and CNN] --> H[Held-out angular error]
```

The CNN experiment is separate from the live heuristic pipeline. Masks are candidates, not validated anatomical segmentation.

## MPIIGaze experiment
Obtain MPIIGaze from https://doi.org/10.18419/darus-3230. The dataset is separate and licensed CC BY-NC-SA 4.0; observe its terms and attribution.

`.\.venv\Scripts\python.exe experiment.py --zip "PATH\TO\MPIIGaze.zip"`

Normalized left-eye crops: p00-p12 train (up to 50 evenly spaced samples per day), p13 validation, p14 test. Seed 42; batch 64; Adam 0.001; 10 epochs. Select the best validation epoch before test.

One run: 24,530 train, 1,498 validation and 1,500 test samples. Best epoch: 7 (validation 6.159 degrees). On p14, mean angular error was 10.894 degrees for the training-mean baseline and 4.530 degrees for the CNN.

This single split is preliminary, not a generalization claim. Repeat across subjects and seeds. Metrics, weights and a plot are in `results/`. No segmentation ground truth or clinical validation is provided.

MPIIGaze: Zhang, Sugano, Fritz and Bulling, “Appearance-Based Gaze Estimation in the Wild,” CVPR 2015. Do not commit the dataset or private research data.

![Validation curve and held-out test comparison](results/evaluation.png)

## Demo and artifacts

[Watch the synthetic PID / MuJoCo demo](results/demo.mp4). It shows a generated target and simulated joint response, not measured human gaze.
Regenerate from the project directory with `.\.venv\Scripts\python.exe demo_video.py`.

- `app.py`: interactive eye-crop heuristics and simulator.
- `live.py`: webcam heuristic demo; press Q to exit. Frames are not saved.
- `vision.py`, `control.py`, `simulator.py`: segmentation, filtering and simulation components.
- `experiment.py`: subject-split evaluation. `results/metrics.json` records the run and `results/cnn.pt` is the selected checkpoint.

## Limitations

The webcam path uses the first detected face and eye, has no calibration, and treats missing segmentation as possible eye loss. Tracking loss is not equivalent to a blink.

The recorded experiment used NumPy 2.3.5 and OpenCV 5.1.0.95. The current pins use NumPy 2.2.6 and OpenCV 4.12.0.88 for the webcam cascade API; reruns may differ.

## Smoke checks
Run `python test_core.py` from the project directory. It checks synthetic pupil localization, missing inputs, debounced eye loss, Kalman prediction, PID bounds and MuJoCo convergence. These are smoke checks, not clinical validation.
The live counter increments only after a 0.06–0.5 second loss and reacquisition while a face is detected. Face loss resets the candidate; this heuristic is not validated against blink labels.

## Using the demos

In Streamlit, upload an eye crop to view pupil and iris candidate masks and normalized pupil displacement. A missing pupil produces a warning; an empty iris candidate is possible.

In the simulator tab, set yaw and pitch targets from -0.6 to 0.6 radians. Each update runs 300 MuJoCo steps from rest and displays the rendered eye and joint position.

The webcam demo detects the first face and eye with OpenCV cascades. Heuristic displacement is Kalman-filtered and scaled to drive the twin. It displays tracking state and possible blink count; press Q to exit.

## Experiment details

The loader reads normalized left-eye images and gaze vectors from MPIIGaze/Data/Normalized/pXX/day*.mat in the authorized ZIP. Images are 36 by 60 pixels, scaled by 255; valid gaze vectors are normalized.

The baseline predicts the mean training gaze vector. The CNN is a small convolutional regressor. Angular error is the mean angle in degrees between normalized predictions and targets.

Rerunning the experiment overwrites results/. The saved checkpoint, metrics and plot document the recorded run; the demo video uses synthetic targets. The dataset is not included.

## Troubleshooting

If the camera cannot open, check permissions and whether another app is using it. If MuJoCo cannot render, check the graphics environment. Other platforms and hardware have not been verified.