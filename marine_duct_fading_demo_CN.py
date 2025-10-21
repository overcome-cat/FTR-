
"""
marine_duct_fading_demo_CN.py

海上大气波导（蒸发波导）小尺度衰落模型仿真（中文输出版）
功能：
1）基于 FTR（两主径缓慢起伏）模型生成复基带信号（LOS+海面反射+扩散）
2）输出包络时间序列动画 GIF（滑动窗口）
3）输出 PDF/CDF 图、K/m 估计、LCR/AFD 指标表
4）自动生成 Word 报告（中文）

依赖：small_scale_fading.py（放在同一目录）
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 或 ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False


from matplotlib.animation import FuncAnimation, PillowWriter

from docx import Document
from docx.shared import Inches

from small_scale_fading import simulate_model, empirical_pdf, empirical_cdf, \
    estimate_K_factor, estimate_m_nakagami, level_crossing_rate, average_fade_duration

# ---------------------------
# 可配置参数
# ---------------------------
out_dir = "outputs_cn"   # 输出目录

# 无线与运动参数
fc = 3.5e9          # 载频 Hz（如 3.5 GHz）
c = 3e8             # 光速 m/s
lam = c / fc        # 波长
v_ship = 12.0       # 船速 m/s（约 23 节）
v_land = 0.0        # 陆地基站速度 m/s
v_rel = abs(v_ship - v_land)
fD = v_rel / lam    # 最大多普勒

# 采样与时长
fs = 2000.0         # 采样率 Hz
T  = 20.0           # 仿真时长 s
N_sos = 48          # SoS 正弦项数量（越大越平滑）

# FTR 参数（两条主径 + 扩散，主径缓慢波动）
Ktot_dB = 10.0      # 主径/扩散功率比（dB）
Delta    = 0.8      # 主径强度平衡（0：一条主径占优；1：两条均衡）
m_slow   = 2.5      # 主径慢波动形状参数（越小波动越深）

# LCR/AFD 评估电平（相对平均包络）
levels_scale = [0.1, 0.3, 0.707]

os.makedirs(out_dir, exist_ok=True)

# ---------------------------
# 1）仿真：FTR 小尺度复信号
# ---------------------------
sig = simulate_model("ftr", {
    "fD": fD, "fs": fs, "T": T,
    "Ktot_dB": Ktot_dB, "Delta": Delta,
    "m_slow": m_slow, "N_sos": N_sos
})
env = np.abs(sig)
time = np.arange(len(env))/fs

# 保存时域样本 CSV（中文列名）
csv_path = os.path.join(out_dir, "时域样本_海上FTR.csv")
df = pd.DataFrame({"时间s": time, "同相I": np.real(sig), "正交Q": np.imag(sig), "包络": env})
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

# ---------------------------
# 2）PDF/CDF 图（中文）
# ---------------------------
def plot_pdf(x, title, path):
    centers, dens = empirical_pdf(x, bins=240)
    plt.figure(figsize=(7,4.5))
    plt.plot(centers, dens)
    plt.xlabel("包络幅度 a")
    plt.ylabel("概率密度")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()

def plot_cdf(x, title, path):
    grids = np.linspace(0, np.quantile(x, 0.999), 320)
    cdf = empirical_cdf(x, grids)
    plt.figure(figsize=(7,4.5))
    plt.plot(grids, cdf)
    plt.xlabel("包络幅度 a")
    plt.ylabel("累积分布（CDF）")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()

pdf_path = os.path.join(out_dir, "概率密度_海上FTR.png")
cdf_path = os.path.join(out_dir, "累积分布_海上FTR.png")
plot_pdf(env, "经验概率密度——海上 FTR", pdf_path)
plot_cdf(env, "累积分布（CDF）——海上 FTR", cdf_path)

# ---------------------------
# 3）包络时间序列动画（中文标题/坐标轴）
# ---------------------------
anim_path = os.path.join(out_dir, "包络动画_海上FTR.gif")
win_secs = 4.0
win_len  = int(win_secs*fs)
step     = int(0.05*fs)  # 每帧 50 ms

fig, ax = plt.subplots(figsize=(7,4.0))
ax.set_xlim(0, win_secs)
ax.set_ylim(0, 1.2*np.quantile(env, 0.995))
ax.set_xlabel("时间 (s)")
ax.set_ylabel("包络 a(t)")
ax.set_title("海上大气波导 FTR——包络（滑动窗口）")
line, = ax.plot([], [])

def init():
    line.set_data([], [])
    return (line,)

def update(frame_start):
    seg = env[frame_start:frame_start+win_len]
    t0  = time[frame_start]
    tt  = np.arange(len(seg))/fs
    line.set_data(tt, seg)
    ax.set_xlim(0, max(win_secs, tt[-1] if len(tt)>0 else win_secs))
    ax.set_title(f"海上大气波导 FTR——包络  (t={t0:.1f}–{t0+len(seg)/fs:.1f}s)")
    return (line,)

frames = list(range(0, max(1, len(env)-win_len), step))
ani = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True, interval=50)
ani.save(anim_path, writer=PillowWriter(fps=20))
plt.close(fig)

# ---------------------------
# 4）指标：K、m、LCR、AFD（中文列名）
# ---------------------------
K_est = estimate_K_factor(env)
m_est = estimate_m_nakagami(env)

rows = []
for sc in levels_scale:
    lvl = sc*np.mean(env)
    lcr = level_crossing_rate(env, fs, lvl)
    afd = average_fade_duration(env, fs, lvl)
    rows.append({
        "电平比例": sc,
        "绝对电平": lvl,
        "电平上穿率(Hz)": lcr,
        "平均衰落时长(s)": afd
    })

metrics = pd.DataFrame(rows)
metrics["K因子估计(线性)"] = K_est
metrics["Nakagami m估计"] = m_est
metrics_path = os.path.join(out_dir, "指标汇总_海上FTR.csv")
metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")



print("完成。输出文件如下：")
print("  动画：", anim_path)
print("  概率密度图：", pdf_path)
print("  累积分布图：", cdf_path)
print("  指标CSV：", metrics_path)
print("  时域样本CSV：", csv_path)
print("  Word报告：", report_path)
