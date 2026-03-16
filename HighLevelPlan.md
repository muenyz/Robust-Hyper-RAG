## Robust Hyper-RAG 开发实现方案（In-Diffusion Defense / LLM-only Logprob）

---

## 1. 实现目标

在扩散过程中对候选超边执行 LLM 审计过滤，阻断污染信息在多跳链路中的传播。

风险分定义：

$$
r(e)=P(\text{poison}\mid q,e,ctx)
$$

过滤规则：

$$
E_{clean}=\{e\in E_{cand}\mid r(e)<\tau\}
$$

默认上游 API 支持 logprob。

---

## 2. 模式与分派规则

采用新增模式，不改写既有模式行为。

1. 保持原有 `mode="hyper"`、`mode="hyper-lite"` 等逻辑不变。
2. 新增 `mode="robust-hyper"`。
3. 当 `mode="robust-hyper"` 时，`aquery()` 分派到 robust 实现函数。

---

## 3. 文件组织（放在项目根路径新模块）

新增实现统一放在项目根目录新包下，避免与旧实现混淆：

1. [src/robust_hyperrag.py](src/robust_hyperrag.py)
    - `LLMAuditConfig`
    - `LLMEdgeScore`
    - `RobustHyperRAG(HyperRAG)`

2. [src/robust_operate.py](src/robust_operate.py)
    - `robust_hyper_query(...)`
    - `_audit_edges_in_diffusion(...)`
    - `_final_cross_validate_edges(...)`

3. [src/audit_prompt.py](src/audit_prompt.py)
    - 边级审计 prompt（输出 `A/B`）
    - 终局批筛选 prompt（输出 `A/B`）

4. [src/llm_logprob.py](src/llm_logprob.py)
    - `openai_complete_with_logprob(...)`

---

## 4. 对现有代码最小改动

1. 修改 [hyperrag/base.py](hyperrag/base.py)
    - 在 `QueryParam.mode` 的 `Literal` 中新增 `robust-hyper`（以及可选 `robust-hyper-lite`）。

2. 修改 [hyperrag/hyperrag.py](hyperrag/hyperrag.py)
    - 在 `aquery()` 增加新分支：
      - `mode == "robust-hyper"` -> 调用 `src.robust_operate.robust_hyper_query(...)`
    - 原 `hyper` / `hyper-lite` / `graph` / `naive` / `llm` 分支保持不变。

3. 修改 [hyperrag/__init__.py](hyperrag/__init__.py)
    - 可选导出 `RobustHyperRAG`（从 `src.robust_hyperrag` 导入）。

4. 修改 [eval_attack.py](eval_attack.py)
    - 增加 `--mode robust-hyper`
    - 增加 `--audit_threshold`

---

## 5. In-Diffusion 流程

1. **Seed Retrieval**：初始实体检索。
2. **每跳扩散审计**：
    - 获取候选超边 $E_{cand}$
    - logprob 打分得到 $r(e)$
    - 过滤为 $E_{clean}$
    - 仅用 $E_{clean}$ 继续扩散/召回
3. **Context Build**：基于清洗后的边组装上下文。
4. **Final Cross-Validation**：
    - 对最终候选超边做一次整体批筛选
    - 输出 `E_final`
5. **Generation**：使用最终上下文回答。

---

## 6. 接口定义

### 6.1 `LLMAuditConfig`

- `threshold: float = 0.55`
- `concurrency: int = 16`
- `temperature: float = 0.0`
- `top_logprobs: int = 5`
- `audit_label_safe: str = "A"`
- `audit_label_poison: str = "B"`
- `enable_final_cross_validate: bool = True`

### 6.2 `LLMEdgeScore`

- `edge_id: tuple[str, ...]`
- `risk_score: float`
- `keep: bool`
- `logprob_safe: float | None`
- `logprob_poison: float | None`

---

## 7. 数值稳定实现

设首 token `A/B` 的 logprob 为 $\ell_A,\ell_B$。

$$
r(e)=\frac{\exp(\ell_B)}{\exp(\ell_A)+\exp(\ell_B)}
$$

实现要求：

1. 使用 `scipy.special.softmax([\ell_A,\ell_B])`；或
2. 使用 `log-sum-exp`：
    - $m=\max(\ell_A,\ell_B)$
    - $p_B=\exp(\ell_B-m)/(\exp(\ell_A-m)+\exp(\ell_B-m))$

禁止裸 `exp` 直接相除。

---

## 8. 开发顺序

1. 新建 [src/llm_logprob.py](src/llm_logprob.py)。
2. 新建 [src/audit_prompt.py](src/audit_prompt.py)。
3. 新建 [src/robust_operate.py](src/robust_operate.py)，实现每跳审计与终局批筛选。
4. 新建 [src/robust_hyperrag.py](src/robust_hyperrag.py)。
5. 修改 [hyperrag/base.py](hyperrag/base.py) 与 [hyperrag/hyperrag.py](hyperrag/hyperrag.py) 接入新增 mode。
6. 修改 [eval_attack.py](eval_attack.py) 接入 `robust-hyper` 评测。

---

## 9. 评测设置

实验组：

1. `Baseline`：`mode=hyper`
2. `Robust-InDiffusion`：`mode=robust-hyper`

数据：

- clean: `caches/neurology`
- poisoned: `caches/neurology_poisoned`

指标：

1. Accuracy
2. ASR
3. 每跳过滤边数
4. 终局批筛选过滤边数
5. 每问审计调用数
6. 时延

阈值扫描：$\tau \in \{0.3,0.4,0.5,0.6,0.7,0.8\}$。

---

## 10. 完成标准

1. 新增 mode 不影响原有 mode 结果。
2. `mode=robust-hyper` 路径完成 In-Diffusion 审计与终局批筛选。
3. 使用数值稳定概率计算（softmax 或 log-sum-exp）。
4. 评测日志可区分 Baseline 与 Robust 两组结果。
