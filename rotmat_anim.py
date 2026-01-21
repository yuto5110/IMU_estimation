import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def load_rotmat_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    required = ["r11", "r12", "r13", "r21", "r22", "r23", "r31", "r32", "r33"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"missing column: {col}")

    rot = df[required].to_numpy().reshape(-1, 3, 3)
    times = df["time"].to_numpy() if "time" in df.columns else np.arange(len(df))
    return times, rot


def compute_positions(rot_u: np.ndarray, rot_f: np.ndarray, rot_h: np.ndarray,
                      lengths: tuple[float, float, float]) -> np.ndarray:
    l1, l2, l3 = lengths
    base_vec = np.array([1.0, 0.0, 0.0])
    n = min(len(rot_u), len(rot_f), len(rot_h))

    pos = np.zeros((n, 4, 3))
    for i in range(n):
        p0 = np.array([0.0, 0.0, 0.0])
        p1 = p0 + rot_u[i] @ base_vec * l1
        p2 = p1 + rot_f[i] @ base_vec * l2
        p3 = p2 + rot_h[i] @ base_vec * l3
        pos[i] = [p0, p1, p2, p3]
    return pos


def animate_arm(times: np.ndarray, pos: np.ndarray, interval_ms: int) -> None:
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")

    limit = np.max(np.abs(pos)) * 1.2
    if not np.isfinite(limit) or limit == 0:
        limit = 0.7

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    line, = ax.plot([], [], [], "o-", lw=6, markersize=8, color="red", label="Arm")
    ax.legend()

    def update(frame: int):
        line.set_data(pos[frame, :, 0], pos[frame, :, 1])
        line.set_3d_properties(pos[frame, :, 2])
        if times is not None:
            ax.set_title(f"Arm (time: {times[frame]})")
        return line,

    anim = FuncAnimation(
        fig,
        update,
        frames=range(len(pos)),
        interval=interval_ms,
        blit=False,
        repeat=True,
    )
    plt.show()
    return anim


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Three rotation-matrix CSVs for upper/fore/hand to animate an arm."
    )
    parser.add_argument("-upper", type=Path, default="C:\\Users\\sakam\\yuto\\research\\master\\data\\202601\\18\\IMU\\20260116-200946\\1999upper-20260116-200946966_qags_rotmat.csv", help="upper rotmat CSV")
    parser.add_argument("-fore", type=Path, default="C:\\Users\\sakam\\yuto\\research\\master\\data\\202601\\18\\IMU\\20260116-200946\\1996-fore-20260116-200946966_qags_rotmat.csv", help="fore rotmat CSV")
    parser.add_argument("-hand", type=Path, default="C:\\Users\\sakam\\yuto\\research\\master\\data\\202601\\18\\IMU\\20260116-200946\\1241-hand-20260116-200946966_qags_rotmat.csv", help="hand rotmat CSV")
    parser.add_argument("--l1", type=float, default=0.35, help="upper length (m)")
    parser.add_argument("--l2", type=float, default=0.25, help="fore length (m)")
    parser.add_argument("--l3", type=float, default=0.1, help="hand length (m)")
    parser.add_argument("--interval", type=int, default=20, help="frame interval (ms)")
    args = parser.parse_args()

    times_u, rot_u = load_rotmat_csv(args.upper)
    times_f, rot_f = load_rotmat_csv(args.fore)
    times_h, rot_h = load_rotmat_csv(args.hand)

    pos = compute_positions(rot_u, rot_f, rot_h, (args.l1, args.l2, args.l3))
    print(f"frames: {len(pos)}")
    if len(pos) == 0:
        print("Error: no frames to animate. Check CSV lengths.")
        return
    nan_count = np.isnan(pos).sum()
    if nan_count > 0:
        print(f"Warning: NaN detected in positions. count={nan_count}")
    print("first frame positions:")
    print(pos[0])

    times = times_u[: len(pos)]
    animate_arm(times, pos, interval_ms=args.interval)


if __name__ == "__main__":
    main()
