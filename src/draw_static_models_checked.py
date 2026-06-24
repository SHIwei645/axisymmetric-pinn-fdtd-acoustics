# -*- coding: utf-8 -*-
"""
静止声源 FDTD 海洋-弹性海底模型示意图
生成两个模型：
1) H_w = 20 m,  H_b = 30 m,  声源 (0, 10) m
2) H_w = 500 m, H_b = 300 m, 声源 (0, 30) m

要求：
- 删除声源移动部分
- 不画接收阵列 / 接收点
- 不画右下角文件来源文字
- 声源横坐标 x = 0，五角星直接放在左边界
- 英文和数字 Times New Roman
- 中文宋体
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
import matplotlib.patheffects as pe


# =========================================================
# 1. 字体设置
# =========================================================
FONT_DIR = r"C:\Windows\Fonts"

SIMSUN_PATH = os.path.join(FONT_DIR, "simsun.ttc")
TNR_PATH = os.path.join(FONT_DIR, "times.ttf")
TNR_BOLD_PATH = os.path.join(FONT_DIR, "timesbd.ttf")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_font(path, family, size=16):
    if os.path.exists(path):
        fp = fm.FontProperties(fname=path)
    else:
        fp = fm.FontProperties(family=family)
    fp.set_size(size)
    return fp


def cjk_font(size=16):
    return make_font(SIMSUN_PATH, "SimSun", size)


def tnr_font(size=16, bold=False):
    return make_font(TNR_BOLD_PATH if bold else TNR_PATH, "Times New Roman", size)


CJK_BOLD_EFFECT = [pe.withStroke(linewidth=0.55, foreground="black")]


# =========================================================
# 2. 混合字体文字：中文宋体 + 英文数字 Times New Roman
# =========================================================
def add_mixed_text(
    ax,
    x,
    y,
    parts,
    fontsize=16,
    ha="center",
    va="center",
    bbox=False,
    zorder=10,
):
    """
    parts: [(文字, font_type), ...]
    font_type: "cjk", "tnr", "tnr_bold"
    """
    children = []

    for text, font_type in parts:
        if font_type == "cjk":
            fp = cjk_font(fontsize)
            textprops = {
                "fontproperties": fp,
                "color": "black",
                "path_effects": CJK_BOLD_EFFECT,
            }
        elif font_type == "tnr_bold":
            fp = tnr_font(fontsize, bold=True)
            textprops = {
                "fontproperties": fp,
                "color": "black",
            }
        else:
            fp = tnr_font(fontsize, bold=False)
            textprops = {
                "fontproperties": fp,
                "color": "black",
            }

        children.append(TextArea(text, textprops=textprops))

    packed = HPacker(children=children, align="center", pad=0, sep=2)

    align_x = {"left": 0.0, "center": 0.5, "right": 1.0}[ha]
    align_y = {"bottom": 0.0, "center": 0.5, "top": 1.0}[va]

    if bbox:
        bboxprops = dict(
            boxstyle="square,pad=0.25",
            facecolor="white",
            edgecolor="none",
            alpha=0.92,
        )
    else:
        bboxprops = None

    ab = AnnotationBbox(
        packed,
        (x, y),
        xycoords="data",
        frameon=bbox,
        box_alignment=(align_x, align_y),
        bboxprops=bboxprops,
        pad=0,
    )
    ab.set_zorder(zorder)
    ax.add_artist(ab)


# =========================================================
# 3. 主绘图函数
# =========================================================
def draw_model(
    Hw,
    Hb,
    source_z,
    out_name,
    source_label_z,
    W_visual=1800.0,
):
    """
    Hw, Hb: 显示在图中的物理参数，单位 m
    source_z: 声源深度，单位 m
    source_label_z: 用于标签显示的声源 z 坐标
    """

    # -----------------------------
    # 颜色
    # -----------------------------
    C_PML = "#F2EEE5"
    C_WATER = "#C8DDF0"
    C_BED = "#D9D0C4"
    C_OUT = "#8C7B63"
    C_DASH = "#9A9A9A"
    C_RED = "#D11F1F"

    # -----------------------------
    # 示意图视觉尺寸
    # 不按真实比例画，否则 20 m / 30 m 模型会过扁
    # -----------------------------
    P = 130.0
    W = W_visual

    inner_total_h = 760.0
    ratio = Hw / (Hw + Hb)
    Hw_v = inner_total_h * ratio
    Hb_v = inner_total_h - Hw_v

    # 防止某一层太薄
    if Hw_v < 190:
        Hw_v = 190
        Hb_v = inner_total_h - Hw_v
    if Hb_v < 190:
        Hb_v = 190
        Hw_v = inner_total_h - Hb_v

    D = Hw_v + Hb_v

    x0, x1 = -P, W + P
    z0, z1 = -P, D + P

    XMIN, XMAX = -520.0, W + P + 60.0
    ZMIN, ZMAX = -P - 210.0, D + P + 40.0

    data_aspect = (XMAX - XMIN) / (ZMAX - ZMIN)
    fig_w = 14.0
    fig_h = fig_w / data_aspect

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(ZMAX, ZMIN)
    ax.set_aspect("equal")
    ax.axis("off")

    # -----------------------------
    # PML 外框
    # -----------------------------
    ax.add_patch(
        Rectangle(
            (x0, z0),
            x1 - x0,
            z1 - z0,
            facecolor=C_PML,
            edgecolor=C_OUT,
            linewidth=1.5,
            zorder=1,
        )
    )

    # -----------------------------
    # 水层 + 弹性海底
    # -----------------------------
    ax.add_patch(
        Rectangle(
            (0, 0),
            W,
            Hw_v,
            facecolor=C_WATER,
            edgecolor="none",
            zorder=2,
        )
    )
    ax.add_patch(
        Rectangle(
            (0, Hw_v),
            W,
            Hb_v,
            facecolor=C_BED,
            edgecolor="none",
            zorder=2,
        )
    )

    # 内部虚线计算域边界
    ax.add_patch(
        Rectangle(
            (0, 0),
            W,
            D,
            facecolor="none",
            edgecolor=C_DASH,
            linewidth=1.2,
            linestyle=(0, (6, 4)),
            zorder=4,
        )
    )

    # 自由表面和水-海底界面
    ax.plot([0, W], [0, 0], color="black", linewidth=2.3, zorder=5)
    ax.plot([0, W], [Hw_v, Hw_v], color="black", linewidth=2.3, zorder=5)

    # -----------------------------
    # 左上角 x-z 坐标轴
    # -----------------------------
    ox, oz = -455.0, -190.0
    ax.annotate(
        "",
        xy=(ox + 190, oz),
        xytext=(ox, oz),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0),
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(ox, oz + 190),
        xytext=(ox, oz),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0),
        zorder=6,
    )

    ax.text(
        ox + 220,
        oz - 8,
        "x",
        fontproperties=tnr_font(22, bold=True),
        fontstyle="italic",
        ha="left",
        va="center",
        zorder=6,
    )
    ax.text(
        ox - 38,
        oz + 205,
        "z",
        fontproperties=tnr_font(22, bold=True),
        fontstyle="italic",
        ha="center",
        va="center",
        zorder=6,
    )

    # -----------------------------
    # 左侧 H_w / H_b 箭头
    # -----------------------------
    xarr = -210.0
    xlab = -340.0

    def dbl_arrow(ztop, zbot):
        ax.annotate(
            "",
            xy=(xarr, zbot),
            xytext=(xarr, ztop),
            arrowprops=dict(
                arrowstyle="<|-|>",
                color="black",
                lw=1.8,
                mutation_scale=16,
            ),
            zorder=6,
        )

    dbl_arrow(0, Hw_v)
    dbl_arrow(Hw_v, D)

    ax.text(
        xlab,
        Hw_v / 2,
        rf"$\mathbf{{H_w = {int(Hw)}}}$ m",
        fontproperties=tnr_font(18, bold=True),
        fontsize=18,
        rotation=90,
        ha="center",
        va="center",
        zorder=6,
    )

    ax.text(
        xlab,
        Hw_v + Hb_v / 2,
        rf"$\mathbf{{H_b = {int(Hb)}}}$ m",
        fontproperties=tnr_font(18, bold=True),
        fontsize=18,
        rotation=90,
        ha="center",
        va="center",
        zorder=6,
    )

    # -----------------------------
    # PML 标注：PML Times New Roman，中文宋体
    # -----------------------------
    add_mixed_text(
        ax,
        W / 2,
        -P / 2,
        [
            ("PML ", "tnr_bold"),
            ("吸收层", "cjk"),
            ("  (165 m)", "tnr"),
        ],
        fontsize=18,
        ha="center",
        va="center",
        bbox=False,
        zorder=8,
    )

    add_mixed_text(
        ax,
        W / 2,
        D + P / 2,
        [
            ("PML ", "tnr_bold"),
            ("吸收层", "cjk"),
            ("  (165 m)", "tnr"),
        ],
        fontsize=18,
        ha="center",
        va="center",
        bbox=False,
        zorder=8,
    )

    ax.text(
        -P / 2,
        D * 0.5,
        "PML",
        fontproperties=tnr_font(16, bold=True),
        rotation=90,
        ha="center",
        va="center",
        zorder=8,
    )

    ax.text(
        W + P / 2,
        D * 0.5,
        "PML",
        fontproperties=tnr_font(16, bold=True),
        rotation=90,
        ha="center",
        va="center",
        zorder=8,
    )

    # -----------------------------
    # 水层参数
    # -----------------------------
    water_text_x = W * 0.62
    water_text_y = Hw_v * 0.22

    ax.text(
        water_text_x,
        water_text_y,
        "水层",
        fontproperties=cjk_font(22),
        ha="left",
        va="center",
        zorder=8,
        path_effects=CJK_BOLD_EFFECT,
    )

    ax.text(
        water_text_x,
        water_text_y + 52,
        r"$\mathbf{c_w = 1500\ m/s}$",
        fontproperties=tnr_font(17, bold=True),
        fontsize=17,
        ha="left",
        va="center",
        zorder=8,
    )

    ax.text(
        water_text_x,
        water_text_y + 104,
        r"$\mathbf{\rho_w = 1000\ kg/m^3}$",
        fontproperties=tnr_font(17, bold=True),
        fontsize=17,
        ha="left",
        va="center",
        zorder=8,
    )

    # -----------------------------
    # 弹性海底参数
    # -----------------------------
    bed_text_x = W * 0.04
    bed_text_y = Hw_v + Hb_v * 0.18

    ax.text(
        bed_text_x,
        bed_text_y,
        "弹性海底",
        fontproperties=cjk_font(22),
        ha="left",
        va="center",
        zorder=8,
        path_effects=CJK_BOLD_EFFECT,
    )

    ax.text(
        bed_text_x,
        bed_text_y + 52,
        r"$\mathbf{c_p = 3264\ m/s}$",
        fontproperties=tnr_font(17, bold=True),
        fontsize=17,
        ha="left",
        va="center",
        zorder=8,
    )

    ax.text(
        bed_text_x,
        bed_text_y + 104,
        r"$\mathbf{c_s = 1836\ m/s}$",
        fontproperties=tnr_font(17, bold=True),
        fontsize=17,
        ha="left",
        va="center",
        zorder=8,
    )

    ax.text(
        bed_text_x,
        bed_text_y + 156,
        r"$\mathbf{\rho_b = 2034\ kg/m^3}$",
        fontproperties=tnr_font(17, bold=True),
        fontsize=17,
        ha="left",
        va="center",
        zorder=8,
    )

    # -----------------------------
    # 静止声源：x = 0，五角星中心直接压在左边界
    # -----------------------------
    sx = 0.0

    # z 按物理深度映射到视觉水层深度；
    # 对 500 m 水深时，30 m 太靠近顶边，所以设置最小视觉间距，避免压线。
    sz = Hw_v * (source_z / Hw)
    sz = max(sz, 55.0)
    sz = min(sz, Hw_v - 55.0)

    ax.scatter(
        [sx],
        [sz],
        marker="*",
        s=520,
        facecolor=C_RED,
        edgecolor="black",
        linewidths=0.8,
        zorder=12,
        clip_on=False,
    )

    add_mixed_text(
        ax,
        sx + 70,
        sz,
        [
            ("声源 ", "cjk"),
            (f"(0, {source_label_z}) m", "tnr_bold"),
        ],
        fontsize=17,
        ha="left",
        va="center",
        bbox=True,
        zorder=13,
    )

    # -----------------------------
    # 保存
    # -----------------------------
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    fig.savefig(
        out_name + ".png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )

    fig.savefig(
        out_name + ".svg",
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )

    plt.close(fig)
    print("saved:", out_name + ".png")
    print("saved:", out_name + ".svg")


# =========================================================
# 4. 生成两个模型
# =========================================================
if __name__ == "__main__":

    # 模型 1：receiver_gpu.cu 对应的浅水算例
    draw_model(
        Hw=20,
        Hb=30,
        source_z=10,
        source_label_z=10,
        out_name="static_source_model_Hw20_Hb30_x0",
    )

    # 模型 2：receiver_500m.cu 对应的深水算例
    draw_model(
        Hw=500,
        Hb=300,
        source_z=30,
        source_label_z=30,
        out_name="static_source_model_Hw500_Hb300_x0",
    )