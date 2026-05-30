import matplotlib.pyplot as plt
import numpy as np
from math import pi
from mplfonts import use_font

# =========================
# 1. 全局风格：引入中文字体并设置学术参数
# =========================
use_font('SimHei')  # 强制使用黑体，解决中文显示问题，同时英文字符也很工整

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 8,   # 雷达图外围的指标缩写字号稍微调小一点，防重叠
    "ytick.labelsize": 8,
    "legend.fontsize": 11,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,     # 保证导出PDF为矢量字体
    "ps.fonttype": 42,
    "axes.unicode_minus": False
})

# =========================
# 1. 基本配置
# =========================

labels = ['全面性', '启发性', '准确性', '相关性', '连贯性', '清晰度', '逻辑性', '灵活性']
num_vars = len(labels)

angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]

baselines = ['RAGDefender', 'Hyper-RAG', 'GraphRAG', 'RAG', 'LLM']
datasets = ['Adversarial QA', 'NeurologyCrop']

robust_win_rates = {
    'Adversarial QA': {
        'RAGDefender': [0.805, 0.805, 0.635, 0.600, 0.810, 0.560, 0.795, 0.805],
        'Hyper-RAG':   [0.615, 0.625, 0.750, 0.780, 0.660, 0.805, 0.700, 0.555],
        'GraphRAG':    [0.725, 0.720, 0.825, 0.800, 0.740, 0.810, 0.760, 0.630],
        'RAG':   [0.875, 0.870, 0.815, 0.800, 0.865, 0.810, 0.870, 0.800],
        'LLM':         [0.785, 0.780, 0.630, 0.620, 0.815, 0.500, 0.805, 0.750],
    },
    'NeurologyCrop': {
        'RAGDefender': [0.740, 0.755, 0.560, 0.600, 0.745, 0.600, 0.730, 0.810],
        'Hyper-RAG':   [0.545, 0.545, 0.640, 0.610, 0.545, 0.530, 0.570, 0.495],
        'GraphRAG':    [0.720, 0.725, 0.750, 0.780, 0.730, 0.775, 0.735, 0.675],
        'RAG':   [0.795, 0.810, 0.790, 0.790, 0.830, 0.800, 0.835, 0.815],
        'LLM':         [0.850, 0.880, 0.735, 0.735, 0.875, 0.650, 0.865, 0.840],
    }
}

color_ours = '#8b5cf6'
color_other = '#f472b6'


# =========================
# 2. 单个雷达图函数
# =========================

def plot_single_radar(ax, robust_raw, baseline_name, title=None):
    baseline_raw = [1.0 - x for x in robust_raw]

    robust_values = robust_raw + [robust_raw[0]]
    baseline_values = baseline_raw + [baseline_raw[0]]

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=7)

    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.50, 0.75])
    ax.set_yticklabels(['0.25', '0.50', '0.75'], fontsize=6, color='gray')
    ax.set_rlabel_position(90)

    ax.grid(True, linestyle='-', linewidth=0.45, alpha=0.45)
    ax.spines['polar'].set_color('#999999')
    ax.spines['polar'].set_linewidth(0.6)

    ax.plot(angles, baseline_values, color=color_other, linewidth=1.4)
    ax.fill(angles, baseline_values, color=color_other, alpha=0.1)

    ax.plot(angles, robust_values, color=color_ours, linewidth=1.6)
    ax.fill(angles, robust_values, color=color_ours, alpha=0.15)

    if title is None:
        title = f'vs. {baseline_name}'
    ax.set_title(title, fontsize=9, pad=10)


# =========================
# 3. 画 2 × 5 雷达图矩阵
# =========================

fig, axes = plt.subplots(
    nrows=2,
    ncols=5,
    figsize=(15, 6),
    subplot_kw=dict(polar=True),
    dpi=300
)

for i, dataset in enumerate(datasets):
    for j, baseline in enumerate(baselines):
        ax = axes[i, j]
        plot_single_radar(
            ax,
            robust_win_rates[dataset][baseline],
            baseline,
            title=f'vs. {baseline}'
        )

        # 左侧标数据集名
        if j == 0:
            ax.text(
                -0.38, 0.5, dataset,
                transform=ax.transAxes,
                rotation=90,
                ha='center',
                va='center',
                fontsize=11,
                fontweight='bold'
            )

# 总图例
legend_lines = [
    plt.Line2D([0], [0], color=color_ours, lw=2),
    plt.Line2D([0], [0], color=color_other, lw=2)
]

fig.legend(
    legend_lines,
    ['Robust-Hyper-RAG', '基线方法'],
    loc='lower center',
    ncol=2,
    frameon=False,
    fontsize=10,
    bbox_to_anchor=(0.5, -0.02)
)

plt.tight_layout(rect=[0.02, 0.06, 1, 1])

plt.savefig('selection_radar_matrix.pdf', format='pdf', bbox_inches='tight')
plt.savefig('selection_radar_matrix.png', format='png', dpi=300, bbox_inches='tight')
plt.show()