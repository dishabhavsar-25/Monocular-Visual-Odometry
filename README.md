# Monocular-Visual-Odometry
## Overview

This task implements a Monocular Visual Odometry (VO) pipeline. The script processes a video feed frame-by-frame, tracks visual features, estimates the camera's motion between frames using epipolar geometry, and visualizes both the tracked features and the camera's estimated 3D trajectory in real time.

![image.png](image.png)

## Core Functions

### fast_eight_point(pts1, pts2, M, refine=True)

Computes the Fundamental Matrix (F) between two images using the Normalized 8-Point Algorithm.

- Parameters:
    - pts1 (ndarray): N x 2 array of matched feature coordinates in the first image.
    - pts2 (ndarray): N x 2 array of matched feature coordinates in the second image.
    - M (float): Normalization scale factor (typically the maximum dimension of the image).
    - refine (bool, optional): If True, applies a heavy non-linear optimization (refineF) to the fundamental matrix. Defaults to True.
- Returns:
    - F_unnorm (ndarray): The 3 x 3 unnormalized Fundamental Matrix.
- Logic:
    1. Normalizes the points using a scaling matrix.
    2. Constructs the linear system based on the epipolar constraint.
    3. Solves for the Fundamental Matrix using Singular Value Decomposition (SVD).
    4. Enforces the rank-2 constraint.
    5. Conditionally refines the matrix and denormalizes it before returning.

### fast_ransac(pts1, pts2, M, num_iters=1000, threshold=2.0)

Robustly estimates the Fundamental Matrix by rejecting outlier feature matches using the RANSAC (Random Sample Consensus) algorithm.

- Parameters:
    - pts1, pts2 (ndarray): N x 2 arrays of matched feature coordinates.
    - M (float): Normalization scale factor.
    - num_iters (int, optional): Number of RANSAC iterations. Defaults to 1000.
    - threshold (float, optional): Error threshold for classifying a point as an inlier. Defaults to 2.0.
- Returns:
    - final_F (ndarray): The best 3 x 3 Fundamental Matrix estimated from the inliers.
    - best_inliers (ndarray): Indices of the points classified as inliers.
- Logic:
    1. Randomly samples 8 point correspondences.
    2. Quickly computes a candidate Fundamental Matrix using fast_eight_point with refine=False to save compute time.
    3. Calculates the Sampson distance (reprojection error) for all points.
    4. Counts inliers that fall below the threshold.
    5. After all iterations, recomputes and refines the Fundamental Matrix once using all identified inliers.

## Main Pipeline (main())

The main() function serves as the entry point and execution loop for the visual odometry system.

### 1. Initialization

- Loads the video file (dataset_video.mp4).
- Defines the camera intrinsic matrix.
- Initializes the TrajectoryVisualizer and the global transformation matrix (T_global).
- Detects the initial set of features in the first frame.

### 2. Processing Loop (Max 200 Frames)

For each new frame, the pipeline executes the following steps:

1. Feature Tracking: Tracks the points from the previous frame to the current frame. If the number of tracked features drops below 15, it redetects new features to maintain tracking stability.
2. RANSAC & Epipolar Geometry: Uses fast_ransac to find inlier matches and compute the Fundamental Matrix.
3. Pose Recovery: Computes the Essential Matrix (E) from the Fundamental Matrix and Intrinsic Matrix. Decomposes E into 4 possible camera pose candidates.
Cheirality Check: Triangulates 3D points for all 4 candidates and selects the pose where the maximum number of 3D points appear in front of both cameras (positive Z-depth).
4. Trajectory Accumulation: Inverts the relative step transformation and multiplies it with the global pose matrix to update the camera's absolute position in the world.
5. Visualization: Updates the Matplotlib 3D trajectory plot. Displays the current video frame with tracked features overlaid as green circles using OpenCV.

**Estimated camera matrix (P):**
[[-1.19122e-01 -5.45061e-01 -1.90356e-01  9.32570e-02]
[ 3.72739e-01 -1.96903e-01  4.69366e-01 -4.95756e-01]
[ 2.82000e-04  1.30000e-04 -6.40000e-05 -1.39300e-03]]

**Estimated Intrinsic Matrix (K):**
[[-5.11960e-01 -3.09350e-02  2.90615e-01]
[-0.00000e+00 -6.11290e-01 -1.55993e-01]
[-0.00000e+00 -0.00000e+00 -3.17000e-04]]

**Estimated Rotation Matrix (R):**
[[-0.249187  0.806466  0.536208]
[-0.382739  0.426592 -0.819469]
[-0.889616 -0.409429  0.202365]]

**Estimated Translation Vector (t):**
[[ 2.329652]
[-0.309768]
[ 4.391945]]

**RANSAC Estimated camera matrix (final_P):**
[[-1.19122e-01 -5.45061e-01 -1.90356e-01  9.32570e-02]
[ 3.72739e-01 -1.96903e-01  4.69366e-01 -4.95756e-01]
[ 2.82000e-04  1.30000e-04 -6.40000e-05 -1.39300e-03]]

**Number of inliers found by RANSAC:** 30

![image.png](image%201.png)

![image.png](image%202.png)
