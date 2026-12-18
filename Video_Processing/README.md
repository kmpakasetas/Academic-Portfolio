# Video Processing and Analysis

Academic projects completed in the Digital Video Processing course at the Department of Computer Engineering and Informatics (CEID), University of Patras.

This collection covers motion estimation, camera-motion compensation, visual object tracking, probabilistic state estimation and video-based gesture recognition. It combines classical computer vision techniques with supervised learning and deep learning-based spatiotemporal modeling.

## Project overview

| Project | Main topics | Methods and models |
| --- | --- | --- |
| Assignment 1 | Optical flow and video stabilization | Lucas–Kanade, corner detection, FAST, SURF, SIFT, RANSAC, affine/projective warping |
| Assignment 2 | Visual object tracking | Sequential Importance Resampling (SIR) particle filters, Kalman filters, Canny, distance transforms |
| Assignment 3 | Video-based gesture recognition | Motion Energy Images, K-NN, DTW, LSTM, MobileNet-v2 + BiLSTM |
| Technical presentation | Visual Tracking in Video | Tracking pipeline, experimental demonstrations, Kalman vs. particle filters |

## 1. Optical flow, motion estimation and video stabilization

### Optical flow and feature extraction

- Implemented Lucas–Kanade optical flow through local least-squares estimation of image motion using spatial and temporal intensity derivatives.
- Used a 15×15 local window and the minimum eigenvalue of the structure tensor to identify reliable motion estimates and reduce the aperture-problem ambiguity.
- Implemented a corner detection function with normalized response thresholding and non-maximum suppression (NMS).
- Compared dense motion-field visualization with sparse flow sampled at detected corner positions.

### Video stabilization

- Estimated global camera displacement from optical flow using median-based aggregation of motion vectors.
- Applied affine and projective geometric transformations, robust motion estimation with RANSAC, temporal smoothing and image warping.
- Compared FAST, SURF and SIFT-based feature pipelines for inter-frame registration, considering matching stability and computation time.
- Evaluated stabilization on street and drone footage containing camera motion and independently moving objects.

**Selected reported processing times:**

| Feature method | Affine stabilization (s/frame) | Projective stabilization (s/frame) |
| --- | ---: | ---: |
| FAST-based | ~0.11 | ~0.07 |
| SURF | ~0.15 | ~0.07 |
| SIFT | ~0.29 | ~0.19 |

The coursework reports that homography-based stabilization improved the visual treatment of perspective changes on the drone sequence. The timings are approximate measurements for the tested implementation, not hardware-independent real-time benchmarks. Generated optical-flow and stabilization videos are referenced in the assignment's `videos_results` folder.

## 2. Visual tracking using particle and Kalman filters

### Sequential Importance Resampling (SIR) particle filters

Implemented visual tracking pipelines for two video sequences with different motion and visibility conditions.

- **Seven-Up sequence:** represented the target by a 55×100-pixel bounding rectangle, with a constrained horizontal-motion model and 500 particles.
- **Coke sequence:** extended the particle state to include position and orientation, using 800 particles to represent a more complex motion model.
- Used Gaussian stochastic motion models, local search windows, Canny edge detection and Euclidean distance transforms to evaluate candidate target states.
- Computed observation likelihoods from distances between the hypothesized target contour and detected image edges, normalized particle weights and resampled the population.
- Investigated tracking behavior during motion, target rotation, background clutter and temporary occlusion.

### Kalman filtering and experimental comparison

- Implemented constant-velocity Kalman trackers, including a four-dimensional position/velocity state and a six-dimensional state incorporating angular motion.
- Derived observations using local edge-based search, then applied the prediction and measurement-update steps.
- Compared tracking quality and qualitative computational trade-offs against the particle filters.

| Sequence | Kalman filter | Particle filter |
| --- | --- | --- |
| Seven-Up: constrained horizontal motion | Stable tracking in the reported trial | Stable tracking in the reported trial |
| Coke: rotation, clutter and occlusion | Lost the target and did not recover in the reported trial | Reacquired the target after occlusion in the reported trial |

These observations illustrate the importance of the motion model, observation ambiguity and uncertainty representation in visual tracking. They are qualitative findings for the particular sequences; no general-purpose tracking accuracy benchmark is claimed.

## 3. Video-based gesture recognition with classical and deep learning methods

Developed and evaluated gesture classification pipelines for four categories: StopGraspOk, No, Rotate and Clic. The coursework used the first 10 sequences per class for training and the remaining sequences for testing.

### Classical computer vision and machine learning

- Built Motion Energy Images (MEI) using consecutive-frame differencing, thresholding and temporal accumulation to represent the spatial extent of movement.
- Applied K-Nearest Neighbors (K-NN) to flattened MEI representations.
- Segmented the hand and extracted frame-level centroid coordinates and bounding-box dimensions to construct motion trajectories.
- Used Dynamic Time Warping (DTW) to compare variable-length trajectories, with K-NN classification of position-only and position-plus-shape features.

### Deep learning and spatiotemporal modeling

- Trained an LSTM-based sequence classifier on four geometric features per frame: centroid position, width and height.
- Used a 32-unit LSTM, sequence-level classification, an Adam optimizer, cross-entropy loss and gradient clipping.
- Built a hybrid CNN–RNN architecture with pretrained MobileNet-v2 as a fixed spatial feature extractor, generating 1,280-dimensional feature vectors for selected frames.
- Applied temporal subsampling (every third frame), sequence normalization and a 16-unit bidirectional LSTM (BiLSTM) for temporal classification.
- Used dropout and L2 regularization to address overfitting in the hybrid architecture.

### Reported test accuracy

| Method | Configuration | Accuracy |
| --- | --- | ---: |
| MEI + K-NN | k = 1 | **94.12%** |
| MEI + K-NN | k = 3 or 5 | 88.24% |
| DTW + K-NN | Centroid trajectory, k = 1 | 82.35% |
| DTW + K-NN | Position and shape, k = 1 | 82.35% |
| LSTM | Four geometric features | 70.59% |
| MobileNet-v2 + BiLSTM | Learned spatial features and temporal modeling | 82.35% |

The hybrid model improved on the geometric-feature LSTM, while the simpler MEI approach achieved the best result on the reported dataset. This comparison illustrates that model complexity does not guarantee better performance, particularly with small controlled datasets. The BiLSTM uses complete sequences rather than demonstrating causal, streaming inference. The reported results should not be treated as independent generalization or deployment benchmarks.

## Technical presentation — Visual Tracking in Video

An accompanying 16-slide PowerPoint presentation, **Οπτική Παρακολούθηση σε Βίντεο (Visual Tracking in Video)**, was prepared for Assignment 2.

The presentation explains the visual tracking problem, state vectors, stochastic motion models, edge-based observation likelihoods, particle weighting and resampling, Kalman prediction/update steps, and the comparative behavior of both trackers during rotation and occlusion. It communicates the implementation and experimental findings through diagrams, result illustrations and an algorithm-comparison table.

## Technologies and skills

- **MATLAB:** numerical programming, video-frame processing, mathematical modeling and visualization.
- **Image Processing, Computer Vision and Deep Learning toolboxes:** edge detection, feature matching, geometric warping, video processing and neural network training.
- **Computer Vision:** optical flow, feature detection, stabilization, object tracking, segmentation and motion analysis.
- **State estimation:** particle filtering, Kalman filtering, probabilistic observation models and occlusion-aware tracking experiments.
- **Machine learning and deep learning:** K-NN, DTW, LSTM, CNN feature extraction, MobileNet-v2, BiLSTM and regularization.
- **Engineering evaluation and communication:** method comparisons, processing-time measurements, test accuracy, visual result analysis and technical presentation.

## Running the projects

Open the corresponding MATLAB scripts in the assignment directories, configure the required input video sequences and image datasets, and ensure the necessary MATLAB toolboxes and pretrained network support are available. Some reports include full script listings and reference generated result videos. The gesture-recognition project requires MATLAB's MobileNet-v2 network support for CNN feature extraction. Exact dependencies and paths should be checked against the individual scripts; a unified execution environment has not been independently verified.

## Academic context

These are coursework implementations and controlled experiments, not production deployments. The projects are relevant to computer vision pipelines that combine visual perception, motion estimation, temporal reasoning and state estimation. Experimental results are presented in the context of the reported conditions, and pretrained feature extraction is distinguished from training a CNN from scratch. The optical-flow report also documents AI-assisted code review and interpretation of results.
