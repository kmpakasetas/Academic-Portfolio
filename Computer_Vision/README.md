# Computer Vision

Academic projects completed at the Department of Computer Engineering and Informatics (CEID), University of Patras, covering classical computer vision, geometric image processing and deep learning-based visual perception.

The projects combine algorithm analysis, practical experimentation, image and video processing, and quantitative evaluation of semantic segmentation and object detection models.

## Project overview

| Project | Main topics |
| --- | --- |
| [Assignment 1](Εργασια_1/) | Multiscale image blending and PSPNet semantic segmentation |
| [Assignment 2](Εργασια_2/) | Geometric transformations, image warping and video synthesis |
| [Assignment 3](Εργασια_3/) | SIFT feature extraction, feature matching and RANSAC |
| [Assignment 4](Εργασια_4/) | ECC / Lucas–Kanade image alignment, corner detection and panoramic mosaicing |
| [Assignment 6](Εργασια_6/) | Object detection evaluation: Faster R-CNN vs. SSD |

## 1. Multiscale image blending and semantic segmentation

**Methods:** Gaussian and Laplacian pyramids, soft masks, multiresolution blending, PSPNet.

- Created six-level image pyramids to blend images at multiple spatial scales, preserving fine details while smoothing low-frequency transitions.
- Designed single- and multi-region masks and applied geometric and photometric adjustments for image compositing.
- Evaluated a PSPNet model using a supplied checkpoint and 500 images from the Cityscapes validation set, with GPU inference on an NVIDIA GeForce GTX 1050 Ti.
- Resized segmentation predictions to the original image resolution using bilinear interpolation and analyzed per-class Intersection over Union (IoU).

**Reported results:** mean IoU of **0.4144**, road IoU of **0.8813**, and vegetation IoU of **0.9129**. The report also discusses the challenges posed by smaller and less frequent classes.

## 2. Geometric image transformations and video synthesis

**Methods:** Affine and projective transformations, spatial interpolation, image warping, alpha blending.

- Applied scaling, rotation, translation and shearing using MATLAB geometric transformation functions.
- Composed transformations around fixed pivot points and generated time-varying image sequences.
- Compared nearest-neighbor, bilinear and bicubic interpolation, examining aliasing, blurring and visual quality.
- Created animated scenes with object rotation, bouncing motion, perspective-inspired scaling and masked compositing.

The experiments demonstrate the relationship between transformation matrices, spatial reference frames, interpolation and the quality of generated video frames.

## 3. Local feature extraction, matching and geometric verification

**Methods:** SIFT, Difference of Gaussians (DoG), gradient histograms, RANSAC.

- Analyzed and experimented with the stages of a MATLAB SIFT implementation: scale-space construction, keypoint detection and localization, orientation assignment, and 128-dimensional feature descriptors.
- Examined subpixel localization using image upsampling and quadratic interpolation.
- Applied feature extraction to photographs and performed descriptor-based matching between images of the same scene.
- Used RANSAC for robust affine geometric verification and rejection of incorrect correspondences.
- Compared the principles and computational trade-offs of SIFT, GLOH and SURF.

**Outcome:** visualized keypoints, initial feature correspondences and geometrically consistent matches, illustrating the importance of outlier rejection in feature-based image registration.

## 4. Image alignment, corner detection and panoramic mosaicing

**Methods:** Enhanced Correlation Coefficient (ECC), Lucas–Kanade (LK), affine registration, Harris–Stephens, FAST (Rosten–Drummond), Shi–Tomasi, RANSAC and image stitching.

- Investigated iterative affine alignment with ECC and Lucas–Kanade, including spatial interpolation, image gradients, warp Jacobians and parameter updates.
- Compared convergence and alignment quality using Peak Signal-to-Noise Ratio (PSNR), across video resolutions, brightness and contrast changes, and additive noise.
- Used MATLAB and Simulink to experiment with geometric transformations and corner detection algorithms.
- Explored panorama generation using corner matching, robust geometric estimation, transformation composition and mask-based image stitching.
- Investigated frame subsampling to improve transformation estimation on difficult image sequences.

**Reported results:** in a selected alignment experiment, final PSNR was approximately **44.5 dB** for 256×256 inputs and **36.5 dB** for 64×64 inputs. ECC showed faster or more robust convergence in the tested scenarios.

## 6. Deep learning-based object detection

**Models:** Faster R-CNN (two-stage detector) and SSD (single-stage detector).

- Evaluated object detection predictions against COCO ground-truth bounding boxes over 5,000 images.
- Used a bounding-box IoU threshold of 0.5 to assess detections and evaluated precision, recall and F1-score.
- Analyzed precision–recall curves and average precision-based evaluation.
- Compared the detection behavior of the two architectures and discussed the accuracy–speed trade-off relevant to real-time vision systems.

| Model | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 0.5539 | 0.6781 | 0.6097 |
| SSD | 0.8955 | 0.2801 | 0.4267 |

These are the values reported for the coursework evaluation setup, not official COCO leaderboard results. Under this setup, Faster R-CNN achieved higher recall and F1-score, while SSD achieved higher precision. Runtime performance was discussed qualitatively.

## Technologies and skills

- **MATLAB and Simulink:** numerical image processing, geometric transformations, feature extraction, video experiments and visualization.
- **Python and PyTorch:** deep learning model evaluation and semantic segmentation inference.
- **Computer Vision:** multiscale representation, image registration, feature matching, robust estimation, segmentation, object detection and image stitching.
- **Evaluation:** IoU, mean IoU, precision, recall, F1-score, precision–recall curves, MSE and PSNR.

## Running the projects

Each assignment is contained in its own directory. MATLAB scripts and Simulink models require the corresponding MATLAB toolboxes. Python-based evaluation requires the appropriate model dependencies, checkpoints and datasets. Check each assignment's scripts and accompanying reports for input paths and configuration; some coursework resources may need to be obtained separately. This overview does not provide a verified, unified execution environment.

## Academic context

These projects are coursework experiments, not production deployments. Model evaluation is distinguished from model training, and results are presented in the context of the reported experiments. Together, they demonstrate foundations relevant to computer vision pipelines, visual perception and the evaluation of AI models for practical vision applications.
