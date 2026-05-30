import numpy as np
import matplotlib.pyplot as plt
from mplfonts import use_font

# =========================
# 1. 全局风格：引入中文字体并设置参数
# =========================
# 强制使用宋体（SimSun），既能显示中文，英文字符也符合学术规范
use_font('SimHei')

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,  # 保证导出PDF时字体是矢量的，不可或缺
    "ps.fonttype": 42,
})

# 方法名通常保持英文专有名词即可
methods =['LLM', 'RAG', 'GraphRAG', 'Hyper-RAG', 'RAGDefender', 'Robust\nHyper-RAG']

# 💡 将指标严格翻译为中文，对齐论文正文的描述
metrics =['全面性', '丰富度', '启发性', '逻辑性', '可读性', '平均分']

adversarial = np.array([[84.25, 77.05, 71.35, 82.03, 83.35, 79.61],[79.85, 75.70, 70.69, 79.30, 81.40, 77.39],[83.50, 80.23, 72.90, 81.25, 82.58, 80.09],[85.10, 81.40, 75.00, 81.60, 82.34, 81.09],[82.80, 74.05, 70.10, 80.60, 82.93, 78.10],[86.20, 82.85, 76.46, 82.57, 83.26, 82.27],
])

neurology = np.array([[82.75, 76.45, 71.82, 82.61, 83.40, 79.41],[79.35, 76.20, 73.55, 80.65, 82.83, 78.52],[81.85, 80.33, 75.44, 82.63, 83.48, 80.75],[84.10, 80.92, 76.56, 83.05, 84.26, 81.78],[84.00, 76.78, 72.77, 81.15, 83.01, 79.54],[86.50, 82.19, 76.73, 83.45, 84.49, 82.67],
])

# 标题加上“数据集”字样，显得更正式
datasets =[
    ("Adversarial QA 数据集", adversarial),
    ("NeurologyCrop 数据集", neurology),
]

colors =[
    "#c8d8e8",  # 全面性
    "#f6e6b9",  # 丰富度
    "#d5eadb",  # 启发性
    "#d9d9e8",  # 逻辑性
    "#8b55d9",  # 可读性
    "#c9b199",  # 平均分
]

# =========================
# 2. 画单个子图
# =========================

def plot_quality_bar(ax, data, title):
    x = np.arange(len(methods))
    n_metrics = len(metrics)
    width = 0.105

    for i, metric in enumerate(metrics):
        offset = (i - (n_metrics - 1) / 2) * width
        ax.bar(
            x + offset,
            data[:, i],
            width=width,
            label=metric,
            color=colors[i],
            edgecolor="black",
            linewidth=0.45,
            zorder=3,
        )

    ax.set_title(title, pad=8)
    ax.set_ylabel("分数") # 💡 纵坐标改为中文
    ax.set_xticks(x)
    ax.set_xticklabels(methods)

    ax.set_ylim(68, 88.8)
    ax.set_yticks([70, 75, 80, 85])

    ax.grid(True, axis="both", linestyle="-", linewidth=0.45, alpha=0.45, zorder=0)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)

    ax.tick_params(direction="out", length=3, width=0.8)


# =========================
# 3. 总图：两个数据集上下排列
# =========================

fig, axes = plt.subplots(
    nrows=2,
    ncols=1,
    figsize=(10.8, 6.8),
    dpi=300,
    sharex=False,
)

for ax, (name, data) in zip(axes, datasets):
    plot_quality_bar(ax, data, name)

# 统一图例放顶部
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    legend_labels,
    loc="upper center",
    ncol=6,
    frameon=False,
    bbox_to_anchor=(0.5, 1.01),
    columnspacing=1.6,
    handlelength=2.6,
    handletextpad=0.5,
)

plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.45)

plt.savefig("scoring_quality_bar_matrix.pdf", format="pdf", bbox_inches="tight")
plt.savefig("scoring_quality_bar_matrix.png", format="png", dpi=300, bbox_inches="tight")
print("图片已保存为 scoring_quality_bar_matrix.pdf")