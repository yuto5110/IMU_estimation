import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.spatial.transform import Rotation as R
import sys

# --- ウィンドウが表示されない場合の対策 ---
import matplotlib
try:
    matplotlib.use('TkAgg') # Windows/Anaconda環境で最も安定したバックエンド
except:
    pass

# 設定：抽出するタイムスタンプの範囲
START_TIME = 72589158
END_TIME = 72592722

def load_and_filter(file_path, label):
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading {label}: {e}")
        return None

    # タイムスタンプでフィルタリング
    mask = (df['time'] >= START_TIME) & (df['time'] <= END_TIME)
    df_filtered = df.loc[mask].copy()
    
    print(f"[{label}] Found {len(df_filtered)} samples in time range.")
    
    if len(df_filtered) == 0:
        print(f"警告: {label} の指定範囲にデータがありません。")
        # デバッグ用：実際のデータの時間範囲を表示
        print(f"   データ全体の範囲: {df['time'].min()} ～ {df['time'].max()}")
        return None
        
    # クォータニオン復元 [w, x, y, z] (0.0001倍を戻す)
    q = df_filtered[['qw', 'qx', 'qy', 'qz']].values * 0.0001
    
    # 正規化（単位クォータニオンにする）
    norm = np.linalg.norm(q, axis=1)[:, np.newaxis]
    q = np.divide(q, norm, out=np.zeros_like(q), where=norm!=0)
    return q

# --- 1. データの読み込み ---
# ファイルパスは実際の環境に合わせて変更してください
path_upper = r"C:\Users\sakam\yuto\research\master\data\202601\18\IMU\20260116-200946\1999upper-20260116-200946966_qags.csv"
path_fore  = r"C:\Users\sakam\yuto\research\master\data\202601\18\IMU\20260116-200946\1996-fore-20260116-200946966_qags.csv"
path_hand  = r"C:\Users\sakam\yuto\research\master\data\202601\18\IMU\20260116-200946\1241-hand-20260116-200946966_qags.csv"

u_q = load_and_filter(path_upper, "Upper")
f_q = load_and_filter(path_fore, "Fore")
h_q = load_and_filter(path_hand, "Hand")

if u_q is None or f_q is None or h_q is None:
    print("\nエラー: 一部のデータが読み込めなかったため終了します。")
    sys.exit()

# データ長を最小のものに揃える
min_len = min(len(u_q), len(f_q), len(h_q))
u_q, f_q, h_q = u_q[:min_len], f_q[:min_len], h_q[:min_len]

# --- 2. キャリブレーション (最初のフレームをT-pose基準とする) ---
def get_rel_rot(q_data):
    # scipy形式 [qx, qy, qz, qw] に入れ替え
    all_rot = R.from_quat(np.column_stack([q_data[:, 1:], q_data[:, 0]]))
    # 最初のフレームの逆回転を掛けて、初期姿勢を「回転なし」にする
    return all_rot[0].inv() * all_rot

rot_u = get_rel_rot(u_q)
rot_f = get_rel_rot(f_q)
rot_h = get_rel_rot(h_q)

# --- 3. 順運動学による座標計算 ---
L1, L2, L3 = 0.35, 0.25, 0.1
# T-poseで腕を横に真っ直ぐ伸ばしている方向をX軸とする
base_vec = np.array([1, 0, 0])

pos = np.zeros((min_len, 4, 3))
for i in range(min_len):
    p0 = np.array([0, 0, 0]) # 肩
    p1 = p0 + rot_u[i].apply(base_vec) * L1 # 肘
    p2 = p1 + rot_f[i].apply(base_vec) * L2 # 手首
    p3 = p2 + rot_h[i].apply(base_vec) * L3 # 指先
    pos[i] = [p0, p1, p2, p3]

# --- 4. 3Dアニメーションの実行 ---
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')
line, = ax.plot([], [], [], 'o-', lw=6, markersize=10, color='red', label='Arm Skeleton')

def init():
    limit = 0.7
    ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    ax.legend()
    return line,

def update(frame):
    # 骨格の更新
    line.set_data(pos[frame, :, 0], pos[frame, :, 1])
    line.set_3d_properties(pos[frame, :, 2])
    ax.set_title(f"Arm Tracking (Frame: {frame}/{min_len})")
    return line,

# repeat=Trueで繰り返し再生
ani = FuncAnimation(fig, update, frames=range(min_len), init_func=init, blit=True, interval=20, repeat=True)

print("アニメーションを表示します。ウィンドウが背面にある場合がありますので確認してください。")
plt.show()