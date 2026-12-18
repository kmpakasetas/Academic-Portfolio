# Digital Image Processing

Academic coursework in Image Processing and Analysis at the Department of Computer Engineering and Informatics (CEID), University of Patras.

This collection presents MATLAB implementations and experimental evaluations of classical digital image processing and computer vision techniques. It covers image enhancement, denoising, restoration, transform coding, edge detection and geometric image registration.

## Project overview

| Part | Exercise / topic | Main methods |
| --- | --- | --- |
| A | 1. Frequency-domain filtering | 2D DFT/IDFT, ideal low-pass filter |
| A | 2. Contrast enhancement | Histogram equalization, CLAHE |
| A | 3. Image denoising | Moving-average and median filters, PSNR |
| A | 4. Image restoration | Adaptive Wiener filtering, PSF estimation, inverse filtering |
| A | 5. Image compression | Block-based 2D DCT, zonal and threshold coding |
| A | 6. Edge and line detection | Sobel, thresholding, Hough transform |
| B | Image registration | SSD, SAD, NCC, SURF, RANSAC and homography |

## Part A — Image processing fundamentals

### 1. Frequency-domain filtering (`ask1.m`)

- Implemented a separable two-dimensional Discrete Fourier Transform (DFT) and inverse DFT through successive one-dimensional FFT and IFFT operations along image rows and columns.
- Applied contrast stretching, spectrum centering and linear/logarithmic magnitude visualization.
- Constructed an ideal low-pass filter and reconstructed the filtered image.
- Examined the loss of fine detail and ringing artifacts associated with abrupt spectral cutoffs.

### 2. Low-light image enhancement (`ask2.m`)

- Analyzed intensity histograms of three low-light road images.
- Compared global histogram equalization against Contrast Limited Adaptive Histogram Equalization (CLAHE).
- Investigated local processing windows, contrast clipping, noise amplification and saturation.
- Observed that CLAHE preserved local details more effectively in the tested unevenly illuminated scenes.

### 3. Image denoising (`ask3.m`)

- Simulated additive Gaussian noise (target SNR of 15 dB), salt-and-pepper noise (20% density), and mixed noise.
- Compared moving-average and median filtering using 3×3 and 5×5 neighborhoods.
- Investigated the effect of filter order when combining nonlinear median filtering with linear smoothing.
- Evaluated the trade-off between noise suppression and preservation of image detail using Peak Signal-to-Noise Ratio (PSNR).

**Selected experimental results:**

| Noise condition | Initial PSNR | Filtering method | Final PSNR |
| --- | ---: | --- | ---: |
| Gaussian | 22.77 dB | Median 3×3 | 22.30 dB |
| Salt and pepper | 11.55 dB | Median 3×3 | 20.49 dB |
| Mixed | 11.31 dB | Median 3×3 → Average 3×3 | 19.32 dB |

For mixed noise, the reverse filtering order achieved 17.03 dB. The experiments show that the appropriate filter and order depend on the noise characteristics, and that smoothing does not necessarily improve PSNR.

### 4. Image restoration and deconvolution (`ask4.m`)

- Applied adaptive Wiener filtering to Gaussian-corrupted images, comparing known and estimated noise variance.
- Estimated a blur system's Point Spread Function (PSF) using an impulse input and computed its frequency response using the 2D FFT.
- Investigated thresholded inverse filtering to address near-zero frequency-response values and numerical instability.
- Examined Mean Squared Error (MSE) and PSNR as restoration-quality metrics.

The reported Wiener filtering experiment achieved 21.78 dB PSNR with both known and estimated noise variance.

### 5. DCT-based transform coding (`ask5.m`)

- Divided images into non-overlapping 32×32 blocks and applied the 2D Discrete Cosine Transform (DCT).
- Compared zonal coding (retaining coefficients in a fixed region) with threshold coding (retaining coefficients according to their magnitude).
- Reconstructed images via inverse DCT at different coefficient-retention ratios and evaluated reconstruction MSE and visual artifacts.

Threshold coding achieved lower reconstruction error in the reported comparison, highlighting the benefit of adapting coefficient selection to image content. Coefficient retention is used as a compression proxy rather than a measured compressed file size.

### 6. Edge and structural line detection (`ask6.m`)

- Applied Gaussian smoothing followed by horizontal and vertical Sobel operators to calculate gradient magnitude.
- Produced binary edge maps through thresholding and overlaid detected edges on the original image.
- Used the Hough transform, peak selection and line extraction to identify major structural line segments in an indoor scene.
- Investigated how threshold and line-selection parameters affect robustness to texture and noise.

## Part B — Intensity-based and feature-based image registration

Designed a series of controlled registration experiments using synthetic transformations and real image pairs.

### Intensity-based registration

- Generated controlled image pairs with known translation, rotation and scaling parameters.
- Implemented exhaustive parameter searches using Sum of Squared Differences (SSD), Sum of Absolute Differences (SAD) and Normalized Cross-Correlation (NCC).
- Compared estimated transformations against ground truth, assessed image overlays and residual error, and analyzed the computational cost of increasing search dimensionality.
- Tested robustness to Gaussian and impulse noise, brightness and contrast changes, and preprocessing with filtering, normalization and histogram equalization.

**Selected parameter-estimation results:**

| Transformation | Ground truth | Estimated |
| --- | --- | --- |
| Translation | (15, −10) px | (15, −10) px |
| Translation and rotation | (20, 15) px; −8° | (20, 15) px; −7° |
| Translation, rotation and scale (NCC) | (10, −5) px; 4°; 1.10 | (9, −5) px; 4°; 1.10 |

### Feature-based registration

- Detected and extracted SURF local features using MATLAB's feature-processing functions.
- Matched descriptors and applied RANSAC-based robust geometric estimation to reject outliers.
- Estimated projective transformations (homographies) and warped images into a common coordinate system.
- Compared feature-based registration with intensity-based exhaustive search on real image pairs.

| Image pair | Initial matches | RANSAC inliers | Rejected matches |
| --- | ---: | ---: | ---: |
| Graffiti scene | 101 | 30 | 71 |
| Stereo checkerboard scene | 219 | 23 | 196 |

The homography improved alignment of the planar graffiti scene. In the stereo example, the checkerboard plane could be aligned, while residual background misalignment demonstrated the geometric limitation of a single homography in scenes with parallax.

## Technologies and skills

- **MATLAB:** numerical programming, matrix operations, FFT/DCT, signal filtering and visualization.
- **Image Processing Toolbox and Computer Vision Toolbox:** image enhancement, spatial filtering, geometric warping, feature detection and matching.
- **Algorithm development:** spatial and frequency-domain processing, robust geometric estimation and controlled parameter searches.
- **Experimental evaluation:** MSE, PSNR, SSD, SAD, NCC, parameter-estimation error and qualitative image analysis.

## Running the projects

The coursework reports identify MATLAB scripts `ask1.m`–`ask6.m` for Part A and `meros_A.m`, `meros_B.m`, `meros_C.m`, `meros_D.m`, `meros_E.m`, `meros_ST.m` and `meros_Z.m` for Part B. Open the corresponding script in MATLAB, ensure the required images and coursework-specific resources are available, and set the input paths as needed. Certain exercises depend on MATLAB toolboxes and supplied resources such as the PSF function. The repository does not include a verified unified execution environment.

## Academic context

These are academic implementations and controlled experiments. Reported outcomes illustrate the tested configurations rather than universal performance guarantees. The projects provide a foundation for computer vision pipelines, particularly image preprocessing, scene alignment, feature extraction and visual quality evaluation.
