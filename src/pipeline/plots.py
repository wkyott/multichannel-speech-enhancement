"""第八章工程图。所有比较图都使用同一条样本的原始 FLOAT WAV 回读值。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


INK = "#122D46"
GRAY = "#46627B"
BLUE = "#1860A4"
TEAL = "#007B70"
AMBER = "#99520D"
VIOLET = "#6946A1"
PAPER = "#F4F7FB"

# 插图仅用短名，原始方法名在 WAV 和指标表中保持不变。
LABELS = {
    "M3_reference": ("M3 输入", "原始混合信号", INK),
    "DAS_GCC_DOA": ("DAS · GCC", "估计方向", BLUE),
    "MVDR_GCC_DOA_Practical_Covariance": ("MVDR · GCC", "估计方向，实用协方差", BLUE),
    "DAS_Oracle_DOA": ("DAS · Oracle", "已知方向，仅诊断", AMBER),
    "MVDR_Oracle_DOA_Practical_Covariance": ("MVDR · Oracle", "已知方向，实用协方差", AMBER),
    "CRN_M3": ("CRN_M3", "冻结模型，单通道", TEAL),
    "target_image_M3": ("M3 目标声像", "混响参考，仅离线", VIOLET),
}


def _context(info):
    angle = info["theta_hat_deg"]
    theta = "无有效角度" if angle is None else f"{angle:+.2f}°"
    return (f'{info["sample_id"]}     /     {info["fs"] / 1000:g} kHz'
            f'     /     目标 RT60  {info["rt60_target"]:g} s'
            f'     /     设定 SNR  {info["snr_target_db"]:+g} dB'
            f'     /     GCC  {theta}')


def _save(fig, path):
    try:
        fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def _architecture(path, info):
    fig, ax = plt.subplots(figsize=(14.5, 8.4), facecolor=PAPER)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 14.5), ylim=(0, 8.4))
    ax.axis("off")

    def text(x, y, label, size, color=INK, bold=False, align="left"):
        ax.text(x, y, label, size=size, color=color, va="center", ha=align,
                weight="bold" if bold else "normal")

    def box(x, y, w, h, fill, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.12",
                                    facecolor=fill, edgecolor=edge, lw=1.1))

    def arrow(x, y, xx, yy, color):
        ax.annotate("", (xx, yy), (x, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.65, color=color,
                                    shrinkA=0, shrinkB=1, mutation_scale=14))

    text(.48, 7.90, "一个入口，两条独立的增强分支", 22, bold=True)
    text(.48, 7.40, _context(info), 11.8, GRAY)
    text(14, 7.91, "08   /   单条验证样本 · 离线流程", 12, BLUE, True, "right")
    ax.plot([.5, 14], [7.04, 7.04], color="#C7D5E5", lw=1)

    box(.45, 2.62, 2.50, 3.23, INK, INK)
    text(.70, 5.46, "输入与校验", 15, "white", True)
    text(.70, 4.98, "YAML  /  manifest", 12, "#CCDDF4")
    text(.70, 4.60, "NPZ  +  JSON", 12, "#CCDDF4")
    text(.70, 4.03, "mixture [T, 6]", 14, "white", True)
    text(.70, 3.57, "M1 至 M6 按序排列", 11.4, "#CCDDF4")
    text(.70, 3.13, "保留 40 点共同延迟", 11.4, "#CCDDF4")

    for y, title, desc, col, fill, edge in [
        (5.62, "GCC-PHAT", "只用六通道混合信号估角", BLUE, "#E7F1FE", "#BCD7F0"),
        (4.38, "Oracle 方向", "固定 0°，仅用于诊断", AMBER, "#FFF2DB", "#EDD3AC"),
        (3.14, "实用协方差", "从带内低能混合帧估计", BLUE, "#E7F1FE", "#BCD7F0"),
        (1.54, "提取 M3 输入", "mixture[:, 2]", TEAL, "#DCF5EE", "#A4DCCF"),
    ]:
        box(3.70, y, 2.87, 1.02, fill, edge)
        text(3.92, y+.70, title, 13.2, col, True)
        text(3.92, y+.33, desc, 11.2, INK)
        arrow(6.57, y+.51, 7.16, y+.51, col)

    # Oracle 是已知常数，不从输入估计。连接线只指向真正使用混合信号的节点。
    ax.plot([2.95, 3.31], [4.22, 4.22], color=GRAY, lw=1.5)
    ax.plot([3.31, 3.31], [2.05, 6.13], color=GRAY, lw=1.5)
    for yy in [6.13, 3.65, 2.05]:
        arrow(3.31, yy, 3.7, yy, TEAL if yy == 2.05 else BLUE)

    box(7.16, 3.14, 3.55, 3.50, "white", "#BCD7F0")
    text(7.41, 6.23, "阵列分支   /   六通道", 14.2, BLUE, True)
    text(7.41, 5.73, "六通道 STFT  +  方向", 11.5)
    text(7.41, 5.28, "DAS    导向矢量除以 6", 11.5)
    text(7.41, 4.83, "MVDR    使用实用协方差", 11.5)
    text(7.41, 4.38, "对角加载比例 0.1，线性求解", 11.5)
    text(7.41, 3.90, "300 至 6800 Hz 带内处理", 11.5, GRAY)
    text(7.41, 3.49, "其余频率沿用 M3", 11.5, GRAY)
    box(7.16, 1.54, 3.55, 1.02, "white", "#A4DCCF")
    text(7.41, 2.24, "单通道分支   /   CRN_M3", 13.2, TEAL, True)
    text(7.41, 1.87, "冻结第 38 轮，复用 M3 相位", 11.2)

    for yy, color in [(4.89, BLUE), (2.05, TEAL)]:
        arrow(10.71, yy, 11.28, yy, color)
    box(11.28, 1.54, 2.77, 5.10, "white", "#C7D5E5")
    text(11.51, 6.23, "保存有效输出", 14.2, bold=True)
    text(11.51, 5.65, "DAS 与 MVDR", 12, BLUE, True)
    text(11.51, 5.23, "GCC 估计方向", 11.4, BLUE)
    text(11.51, 4.86, "Oracle 诊断方向", 11.4, AMBER)
    text(11.51, 4.23, "M3 原始输入", 12, INK, True)
    text(11.51, 3.79, "CRN_M3 增强", 12, TEAL, True)
    text(11.51, 3.10, "16 kHz，单通道", 11.4, GRAY)
    text(11.51, 2.68, "原始 FLOAT WAV", 11.4, GRAY)
    text(11.51, 2.26, "试听版共享增益", 11.4, GRAY)
    text(11.51, 1.88, "各阶段独立记录", 11.4, GRAY)
    arrow(12.67, 1.54, 12.67, 1.13, VIOLET)
    box(.45, .30, 13.60, .83, "#EEEAF9", "#D3C8EF")
    text(.70, .72, "输出后离线评分", 12.5, VIOLET, True)
    text(2.85, .72, "M3 target_image 与 active_mask 仅用于评分，计算相对 M3 输入的 SI-SDRi。单条验证样本仅检查接口。", 11.4)
    _save(fig, path)


def _comparison(path, waves, st, info, spectrum):
    fs = info["fs"]
    n = len(waves)
    duration = len(next(iter(waves.values()))) / fs
    if spectrum:
        specs = [np.abs(st.stft(w)[0]) for w in waves.values()]
        reference = max(max(s.max() for s in specs), 1e-12)
        title = "声谱图对照"
        note = "512 点周期 Hann 窗，帧移 128 点。0 dB 对应本图全部声谱的共同峰值，色标下限为 -75 dB。"
    else:
        limit = max(max(np.max(np.abs(w)) for w in waves.values()), 1e-8) * 1.05
        title = "时域波形对照"
        note = "各行使用相同的线性幅度范围，保留原始电平与时间对齐。M3 目标声像保留房间混响。"

    height = 2.6 + 1.34*n
    fig, axes = plt.subplots(n, 1, figsize=(14.5, height), sharex=True,
                             squeeze=False, facecolor="white")
    fig.subplots_adjust(left=.192, right=.90 if spectrum else .964,
                        top=1-1.38/height, bottom=1.13/height, hspace=.19)
    fig.text(.038, 1-.46/height, title, size=21, color=INK, weight="bold", va="center")
    fig.text(.038, 1-.99/height, _context(info), size=11.8, color=GRAY, va="center")
    fig.text(.964, 1-.46/height, "08   /   单样本接口检查", size=12, color=BLUE,
             ha="right", va="center", weight="bold")

    for i, (key, wave) in enumerate(waves.items()):
        ax = axes[i, 0]
        name, desc, color = LABELS[key]
        y = (ax.get_position().y0 + ax.get_position().y1) / 2
        fig.text(.038, y+.145/height, name, size=12, color=color, weight="bold", va="center")
        fig.text(.038, y-.165/height, desc, size=9.4, color=GRAY, va="center")
        ax.tick_params(axis="both", labelsize=9.5, colors=GRAY, length=0, pad=5)
        ax.spines[:].set_visible(False)
        if spectrum:
            db = 20*np.log10(np.maximum(specs[i]/reference, 1e-12))
            # 每个像素以对应的 STFT 帧中心和真实频点为中心。
            dt, df = 128/fs, fs/512/1000
            extent = (-dt/2, (db.shape[1]-.5)*dt, -df/2, (db.shape[0]-.5)*df)
            im = ax.imshow(db, origin="lower", extent=extent, aspect="auto", cmap="magma",
                           vmin=-75, vmax=0, interpolation="nearest")
            ax.set(ylim=(0, fs/2000), yticks=[0, 4, 8], yticklabels=["0", "4", "8 kHz"])
        else:
            ax.set_facecolor(PAPER)
            ax.grid(axis="x", color="#DBE5EF", linewidth=.6)
            ax.axhline(0, color="#C1D0DF", lw=.6)
            ax.plot(np.arange(wave.size)/fs, wave, lw=.38, color=color)
            ax.set(ylim=(-limit, limit), yticks=[-.8*limit, 0, .8*limit])
            ax.yaxis.set_major_formatter("{x:.2g}")
        ax.set_xlim(0, duration)

    axes[-1, 0].set_xlabel("时间 (s)", size=11, color=GRAY)
    if spectrum:
        cax = fig.add_axes([.918, 1.13/height, .012, 1-2.51/height])
        cb = fig.colorbar(im, cax=cax, ticks=[-75, -60, -45, -30, -15, 0])
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=9.5, colors=GRAY, length=0, pad=5)
        cb.ax.set_title("dB", fontsize=10, color=GRAY, pad=7)
    fig.text(.038, .25/height, note, size=10.6, color=GRAY, va="center")
    _save(fig, path)


def render(directory: Path, waves: dict[str, np.ndarray], st, info: dict) -> None:
    """仅显示实际存在的分支。原始 WAV 的长度和有效性由输出模块先行检查。"""
    ordered = {key: waves[key] for key in LABELS if key in waves}
    if not ordered or set(ordered) != set(waves):
        raise ValueError(f"Unexpected plot inputs: {list(waves)}")
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                             "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False}):
        _architecture(directory / "architecture.png", info)
        _comparison(directory / "waveforms.png", ordered, st, info, False)
        _comparison(directory / "spectrograms.png", ordered, st, info, True)
