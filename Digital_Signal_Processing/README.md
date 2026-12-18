# Digital Signal Processing

Academic coursework in Digital Signal Processing Applications at the Department of Computer Engineering and Informatics (CEID), University of Patras.

This collection explores statistical signal processing, spectral estimation, low-dimensional representations, sparse learning, image restoration and classical machine learning. The projects combine mathematical derivations, MATLAB experiments and quantitative evaluation.

## Project overview

| Project | Topics | Main methods |
| --- | --- | --- |
| Assignment 1 | High-resolution spectral estimation | Pisarenko, MUSIC, Eigenvector (EV) method |
| Assignment 2 | Low-rank modeling and optimal filtering | Karhunen–Loève transform, PCA, eigenfilters |
| Assignment 3 | Dictionary learning and image restoration | GenOMP, K-SVD, sparse coding, denoising, inpainting |
| Assignment 4 | Facial attribute classification | Eigenfaces, Fisher LDA, PCA, L1/L2 clustering |
| Classification | Unsupervised clustering and feature expansion | K-means, Euclidean distances, feature standardization |

## 1. High-resolution spectral estimation

Investigated the estimation of frequencies, amplitudes and noise variance in stochastic processes containing complex exponential signals and additive white noise.

- Analyzed autocorrelation matrices, eigenvalue decomposition and the orthogonality of signal and noise subspaces.
- Applied Pisarenko harmonic decomposition to single- and multi-component signals.
- Compared MUSIC and Eigenvector (EV) pseudospectra with different observation-vector dimensions, noise levels, spectral separations and component amplitudes.
- Examined the limitations of subspace methods when weak components cannot be reliably distinguished from noise.

**Selected reported result:** for a two-component process, Pisarenko estimated angular frequencies of 1.0473 and 1.2567 rad/sample, approximately matching the theoretical values of π/3 and 0.4π. The estimated noise variance was 1.0000.

The multi-component experiments also illustrated how increasing the observation-vector dimension improved frequency separation in the tested configuration.

## 2. Low-rank modeling and eigenfilters

### Karhunen–Loève transform (PCA)

- Estimated sample covariance matrices from the provided signal realizations and computed sorted eigenvalues and eigenvectors.
- Projected signals onto leading principal components and reconstructed low-rank approximations.
- Investigated the relationship between retained dimensionality, discarded eigenvalues, reconstruction error and transmission noise.
- Compared performance over a range of signal-to-noise ratios (SNRs) to study the trade-off between model compression and noise suppression.

**Selected reported result:** retaining 30 of 100 principal components produced a mean squared reconstruction-error energy of 2955.644542, equal to the sum of the discarded eigenvalues to the reported numerical precision.

### Eigenfilter design

- Generated noisy stochastic sinusoidal signals using additive white Gaussian noise (AWGN).
- Designed a data-driven finite impulse response (FIR) eigenfilter using the dominant eigenvector of an estimated autocorrelation/covariance matrix under the white-noise assumption.
- Investigated the filter through time-domain outputs and spectral analysis, linking eigenvalue optimization to SNR maximization.

## 3. Dictionary learning, sparse coding and image restoration

Built an image representation workflow based on an overcomplete learned dictionary and sparse reconstruction.

- Represented grayscale images as normalized 8×8 patches and learned a 64×256 overcomplete dictionary.
- Used Generalized Orthogonal Matching Pursuit (GenOMP) for sparse coefficient estimation and K-SVD for dictionary-atom updates.
- Tracked reconstruction error across 15 training epochs and visualized initial and learned dictionary atoms.
- Evaluated reconstructions of training and previously unseen images, using a sparsity limit of four atoms in the reported reconstruction experiment.
- Applied sparse representations to image denoising and inpainting under different noise and degradation conditions.
- Studied how reconstruction quality depends on image structure, dictionary specialization, sparsity and noise level.

**Selected reported reconstruction results:** MSE of 0.00182 for a training-set cat image and 0.00215 for an unseen cat image. The report also compares images outside the training domain and discusses why low pixel reconstruction error does not necessarily imply semantic recognition.

## 4. Eigenfaces and Fisher LDA — facial attribute classification

Compared unsupervised and supervised dimensionality reduction and classification methods on two binary facial-attribute tasks: hair/no hair and glasses/no glasses.

- Used PCA to obtain compact Eigenface representations, followed by clustering using L2/mean and L1/median-based updates.
- Applied Fisher Linear Discriminant Analysis (FLDA) to seek a projection maximizing between-class separation relative to within-class scatter.
- Evaluated the methods using a reported split of 320 training images and 80 test images per task.
- Analyzed confusion matrices, accuracy, precision, recall, specificity and F1-score.
- Studied Canonical Correlation Analysis (CCA) theoretically as an approach to relating different feature sets.

### Reported test accuracy

| Method | Hair / no hair | Glasses / no glasses |
| --- | ---: | ---: |
| Fisher LDA | **98.75%** | **95.00%** |
| PCA + L2 clustering | 56.25% | 58.75% |
| PCA + L1 clustering | 55.00% | 58.75% |

These results are specific to the coursework's reported data split and experimental conditions. The comparison illustrates the difference between variance-preserving representations and supervised discriminative projections; it is not evidence that the measured performance generalizes to other data. This task concerns attribute classification, not identity recognition.

## 5. K-means clustering and feature-space expansion

- Clustered 200 two-dimensional samples into two groups using K-means with Euclidean distance.
- Compared predicted groups to known reference labels, accounting for permutation of cluster identities.
- Visualized cluster assignments and errors in 2D and after adding a standardized squared-distance feature in 3D.
- Investigated whether feature-space expansion improved separation of overlapping stochastic distributions.

| Configuration | Reported clustering error |
| --- | ---: |
| Original 2D representation | 38.5% |
| Expanded 3D representation | 37.5% |

The 3D feature was constructed using the known centroid of the first ground-truth group. Consequently, this second experiment is a label-informed exploratory comparison, not a fully unsupervised or independent generalization evaluation. The limited improvement illustrates the challenge of separating overlapping distributions with the tested feature representation.

## Technologies and skills

- **MATLAB:** numerical and matrix computation, signal generation, eigenvalue decomposition, filtering, visualization and experimental analysis.
- **Statistical signal processing:** autocorrelation, covariance, stochastic processes, spectral analysis, noise modeling and subspace methods.
- **Optimization and representation learning:** PCA, Rayleigh quotient, sparse approximation, SVD, dictionary learning and Fisher's discriminant criterion.
- **Classical machine learning:** unsupervised clustering, supervised classification and feature-space analysis.
- **Evaluation:** reconstruction MSE, SNR, spectral peaks, confusion matrices, accuracy, precision, recall, specificity and F1-score.

## Running the projects

Each project includes coursework scripts and accompanying reports. Open the corresponding MATLAB scripts in their own directories, ensure that required datasets, helper functions and toolboxes are available, and adjust input paths if needed. The low-rank modeling experiments require the supplied `U.mat` data. Dictionary learning and facial attribute experiments require their associated image datasets and helper functions. A unified execution environment has not been verified.

## Academic context

These projects demonstrate foundations relevant to modern machine learning and computer vision pipelines, particularly data preprocessing, statistical representation, dimensionality reduction, image reconstruction, feature learning and evaluation of classification methods. The reported outcomes describe the coursework experiments rather than production deployments or externally validated benchmarks.
