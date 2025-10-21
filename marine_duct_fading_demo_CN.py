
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

# ---------------------------
# 5）自动生成 Word 报告（中文）
# ---------------------------
doc = Document()
doc.add_heading("海上大气波导小尺度衰落模型（FTR）仿真报告", level=1)

p = doc.add_paragraph()
run = p.add_run("场景说明：")
run.bold = True
p.add_run("陆地基站与海上移动船只之间的链路，受蒸发波导影响产生增强传播。信道由两条强主径（直达径与海面反射径）以及扩散散射组成，采用 FTR（Fluctuating Two-Ray）模型描述。")

doc.add_heading("模型与参数", level=2)
doc.add_paragraph(f"载频 fc = {fc/1e9:.2f} GHz，波长 λ = {lam:.3f} m。")
doc.add_paragraph(f"相对速度 v_rel = {v_rel:.2f} m/s ⇒ 最大多普勒 f_D = {fD:.1f} Hz。")
doc.add_paragraph(f"采样率 fs = {fs:.1f} Hz，仿真时长 T = {T:.1f} s。")
doc.add_paragraph(f"FTR 参数：K_total = {Ktot_dB:.1f} dB，Δ = {Delta:.2f}，m_slow = {m_slow:.2f}；SoS 正弦数 = {N_sos}。")

doc.add_heading("输出内容", level=2)
doc.add_paragraph("1）包络时间序列动画（GIF，展示 4 秒滑动窗口）。")
doc.add_picture(anim_path, width=Inches(5.5))
doc.add_paragraph("2）包络概率密度与累积分布图。")
doc.add_picture(pdf_path, width=Inches(5.5))
doc.add_picture(cdf_path, width=Inches(5.5))

doc.add_paragraph("3）统计指标（在若干相对电平下的电平上穿率 LCR 与平均衰落时长 AFD；以及参数估计结果）：")
table = doc.add_table(rows=1, cols=len(metrics.columns))
hdr_cells = table.rows[0].cells
for j, col in enumerate(metrics.columns):
    hdr_cells[j].text = col
for _, row in metrics.iterrows():
    cells = table.add_row().cells
    for j, col in enumerate(metrics.columns):
        cells[j].text = f"{row[col]}"

doc.add_paragraph("CSV 文件：指标 → " + os.path.basename(metrics_path) + "；时域数据 → " + os.path.basename(csv_path))

doc.add_heading("说明", level=2)
doc.add_paragraph(
    "• FTR 能刻画两条主径的相干叠加以及主径幅度的缓慢波动，适合海上蒸发波导环境。\n"
    "• K_total 控制主径相对扩散分量的强弱；Δ 控制两条主径的强度平衡；m_slow 控制主径慢波动的深度。\n"
    "• LCR 反映包络上穿某一电平的速率；AFD 反映包络低于该电平时的平均持续时间。"
)

report_path = os.path.join(out_dir, "海上大气波导小尺度衰落模型报告.docx")
doc.save(report_path)

print("完成。输出文件如下：")
print("  动画：", anim_path)
print("  概率密度图：", pdf_path)
print("  累积分布图：", cdf_path)
print("  指标CSV：", metrics_path)
print("  时域样本CSV：", csv_path)
print("  Word报告：", report_path)
