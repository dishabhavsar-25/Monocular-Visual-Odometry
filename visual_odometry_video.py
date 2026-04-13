"""
Visual Odometry — Video Input
==============================
Reads a single RGB video file, estimates the camera trajectory frame-by-frame,
and displays it live using odometry_visualizer.py.

Pipeline per frame pair
-----------------------
  1. Shi-Tomasi corner detection  (on previous frame when tracks run low)
  2. Lucas-Kanade optical flow    (track 2D features to current frame)
  3. RANSAC Eight-Point           (estimate Fundamental matrix F)
  4. Essential matrix             E = K^T F K
  5. Recover R, t from E          (cv2.recoverPose — cheirality-checked)
  6. Accumulate global pose       (chain R, t increments)
  7. Visualise                    (odometry_visualizer.py)

Fixed intrinsic matrix K (freiburg1)
-------------------------------------
  fx = 517.3   fy = 516.5
  cx = 318.6   cy = 255.3

Usage
-----
  python visual_odometry_video.py --video path/to/video.avi
  python visual_odometry_video.py --video path/to/video.avi --max-frames 50
  python visual_odometry_video.py --video path/to/video.avi --max-frames 50 --save-plot traj.png
"""

import argparse
import sys
import cv2
import numpy as np
from odometry_visualizer import TrajectoryVisualizer

# ── Fixed camera intrinsics ──────────────────────────
K = np.array([
    [517.3,   0.0, 318.6],
    [  0.0, 516.5, 255.3],
    [  0.0,   0.0,   1.0],
], dtype=np.float64)

DIST = np.zeros(4, dtype=np.float64)   # assume no lens distortion


# ═════════════════════════════════════════════════════════════════════════════
#  Feature helpers
# ═════════════════════════════════════════════════════════════════════════════

SHI_PARAMS = dict(maxCorners=500, qualityLevel=0.01, minDistance=10, blockSize=7)

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


def detect(gray: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
    """Shi-Tomasi detection → (N, 1, 2) float32."""
    pts = cv2.goodFeaturesToTrack(gray, mask=mask, **SHI_PARAMS)
    return pts if pts is not None else np.zeros((0, 1, 2), dtype=np.float32)


def track(prev_gray: np.ndarray, curr_gray: np.ndarray,
          prev_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    LK optical flow with forward-backward consistency check.

    Returns
    -------
    prev_good : (K, 2) — source points that were tracked reliably
    curr_good : (K, 2) — their positions in the current frame
    """
    if len(prev_pts) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))

    curr_pts, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **LK_PARAMS)
    back_pts, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, curr_pts, None, **LK_PARAMS)

    fb_err = np.linalg.norm(prev_pts - back_pts, axis=2).flatten()   # (N,)
    good   = (st1.flatten() == 1) & (st2.flatten() == 1) & (fb_err < 1.0)

    return prev_pts[good].reshape(-1, 2), curr_pts[good].reshape(-1, 2)


# ═════════════════════════════════════════════════════════════════════════════
#  Pose estimation from 2-D correspondences (no depth needed)
# ═════════════════════════════════════════════════════════════════════════════

def estimate_pose(prev_pts: np.ndarray, curr_pts: np.ndarray
                  ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Estimate relative rotation R and translation t (unit vector) between two
    frames using the Essential Matrix.

    Steps
    -----
    1. findEssentialMat  (RANSAC, 5-point algorithm)
    2. recoverPose       (cheirality check selects correct R, t from 4 solutions)

    Returns
    -------
    R : (3, 3) rotation matrix
    t : (3, 1) unit translation vector
    Both None if estimation fails (too few points / degenerate configuration).
    """
    MIN_PTS = 8
    if len(prev_pts) < MIN_PTS:
        return None, None

    E, mask = cv2.findEssentialMat(
        prev_pts, curr_pts, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )

    if E is None:
        return None, None

    inliers, R, t, _ = cv2.recoverPose(E, prev_pts, curr_pts, K, mask=mask)

    if inliers < MIN_PTS:
        return None, None

    return R, t


# ═════════════════════════════════════════════════════════════════════════════
#  Pose accumulator
# ═════════════════════════════════════════════════════════════════════════════

class PoseAccumulator:
    """
    Chains incremental (R, t) estimates into a global camera trajectory.

    recoverPose gives  T_{curr ← prev}  (maps prev-frame coords into curr frame).
    We want the inverse: camera centre in world coordinates.
    """

    def __init__(self):
        self.R = np.eye(3)          # world ← camera  rotation
        self.t = np.zeros((3, 1))   # world ← camera  translation

    def update(self, R_rel: np.ndarray, t_rel: np.ndarray):
        """Compose the new relative pose."""
        # T_new = T_rel ∘ T_old
        # Camera position:  c = -R^T t
        # After composition: R ← R_rel @ R,  t ← R_rel @ t + t_rel
        self.t = self.R @ t_rel + self.t   # equivalent: accumulate in world frame
        self.R = R_rel @ self.R

    def position(self) -> np.ndarray:
        """Camera centre in world frame: c = -R^T t."""
        return (-self.R.T @ self.t).flatten()


# ═════════════════════════════════════════════════════════════════════════════
#  Main VO loop
# ═════════════════════════════════════════════════════════════════════════════

def run(video_path: str, max_frames: int = 0, save_plot: str = ""):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"[ERROR] cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    print(f"[video] {total} frames  @  {fps:.1f} fps")
    if max_frames > 0:
        print(f"[video] processing first {max_frames} frames")

    pose = PoseAccumulator()
    viz  = TrajectoryVisualizer()
    viz.add_pose(pose.position())   # origin

    prev_gray = None
    prev_pts  = np.zeros((0, 1, 2), dtype=np.float32)

    frame_idx  = 0
    n_failures = 0
    MIN_TRACKS = 100    # re-detect when active tracks drop below this

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames > 0 and frame_idx >= max_frames:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── First frame: just seed features ────────────────────────────────
        if prev_gray is None:
            prev_pts  = detect(gray)
            prev_gray = gray
            frame_idx += 1
            continue

        # ── Re-detect if track count is low ────────────────────────────────
        if len(prev_pts) < MIN_TRACKS:
            mask = np.ones_like(gray) * 255
            for pt in prev_pts.reshape(-1, 2):
                cv2.circle(mask, (int(pt[0]), int(pt[1])), 10, 0, -1)
            new_pts = detect(gray, mask=mask)
            prev_pts = np.vstack([prev_pts, new_pts]) if len(prev_pts) else new_pts

        # ── Track ───────────────────────────────────────────────────────────
        prev_good, curr_good = track(prev_gray, gray, prev_pts)

        # ── Estimate pose ────────────────────────────────────────────────────
        R, t = estimate_pose(prev_good, curr_good)

        if R is None:
            print(f"[frame {frame_idx:4d}] pose failed (tracks={len(prev_good)})")
            n_failures += 1
        else:
            pose.update(R, t)
            cam_pos = pose.position()

            if frame_idx % 10 == 0:
                print(f"[frame {frame_idx:4d}]  tracks={len(prev_good):3d}  "
                      f"pos=({cam_pos[0]:+.3f}, {cam_pos[1]:+.3f}, {cam_pos[2]:+.3f})")

            viz.add_pose(cam_pos)
            viz.visualize()

        # ── Prepare next iteration ───────────────────────────────────────────
        prev_gray = gray
        prev_pts  = curr_good.reshape(-1, 1, 2).astype(np.float32) \
                    if len(curr_good) > 0 else np.zeros((0, 1, 2), dtype=np.float32)

        # Live frame preview (press Q to quit)
        disp = frame.copy()
        for pt in curr_good:
            cv2.circle(disp, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)
        cv2.putText(disp, f"frame {frame_idx}  tracks {len(curr_good)}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("VO — press Q to stop", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[user] quit")
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n[done]  {frame_idx} frames processed,  {n_failures} failures")

    # ── Final static plot ────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg" if save_plot else "TkAgg")

    viz.visualize()

    if save_plot:
        viz.fig.savefig(save_plot, dpi=150, bbox_inches="tight")
        print(f"[viz]  trajectory saved → {save_plot}")
    else:
        import matplotlib.pyplot as plt
        plt.ioff()
        plt.show()


# ═════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RGB-D Visual Odometry on video input")
    ap.add_argument("--video",       required=True,            help="Path to input video file")
    ap.add_argument("--max-frames",  type=int,  default=50,    help="Max frames to process (0 = all)")
    ap.add_argument("--save-plot",   default="trajectory.png", help="Save trajectory plot to this path")
    args = ap.parse_args()

    run(
        video_path = "dataset_video.mp4",
        max_frames = args.max_frames,
        save_plot  = args.save_plot,
    )
