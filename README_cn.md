<div align="center">
  <h1>CARE</h1>
  <h3>能力感知路由集成：非稳态股票收益预测</h3>

  [![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
  [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

  <p>
    <b>不要建模市场。建模你的模型。</b><br>
    <sub>--- CARE 的核心哲学</sub>
  </p>

  [**English**](README.md)
</div>

---

## CARE 是什么？

金融市场永远在变。牛市里好用的模型，在危机中会崩溃。传统做法是把市场分成若干个状态（regime），每个状态训练一个模型，来了新数据就按状态分配——但这有个根本问题：状态标签描述的是"市场长什么样"，而不是"哪个模型会好用"。

CARE 换了一种思路：

1. **建一群多样化的专家** — 在不同数据切片上训练 XGBoost（时间段、波动率水平、涨跌方向），外加一个 Ridge 线性模型。每个专家的"视角"不同，犯的错也互不相关。
2. **持续追踪谁靠谱** — 对每个专家，每天算它的预测和真实收益之间的横截面秩相关系数（Rank IC），然后取 20 天滚动平滑。得到一个 7 维向量——告诉你最近谁表现好。
3. **让神经网络学到该信谁** — 一个轻量 MLP 吃进这些能力信号，输出 7 个专家的 softmax 权重。门控网络的训练目标只有一个：最大化验证集上的 Pearson IC。

整个系统从来没见过"regime 标签"。它只通过优化预测相关性来发现该信谁。

![CARE 架构图](care.jpg)

## 快速开始

### 安装

```bash
git clone https://github.com/anonymous/care.git
cd care
pip install -r requirements.txt
```

### 运行示例

```bash
python example/run_example.py
```

这会生成带有两个隐状态的合成金融数据，然后跑完整的 CARE 消融实验（7 个异质专家 + 7 个同质专家、能力信号计算、三个门控网络训练、四条基线评估）。输出结果表并保存 `results.csv`。

### 在自己的数据上用

```python
from care.ablation import run_ablation

results = run_ablation(
    X_train, y_train, returns_train, volatility_train,
    trend_train, years_train, dates_train,
    X_val, y_val, returns_val, volatility_val,
    trend_val, dates_val, risk_val,
    X_test, y_test, returns_test, volatility_test,
    trend_test, dates_test, risk_test,
    verbose=True,
)
```

或分步使用各个组件：

```python
from care.experts import train_heterogeneous_experts
from care.competence import compute_competence_signals, build_gate_inputs
from care.gate import LatentMarketGate, train_gate, predict_ensemble

# 1. 训练专家
preds = train_heterogeneous_experts(...)

# 2. 计算能力信号
ric = compute_competence_signals(preds_train, returns, dates)

# 3. 组装门控输入
X_gate = build_gate_inputs(ric, raw_features, volatility, trend)

# 4. 训练门控网络
gate = LatentMarketGate(n_input=X_gate.shape[1], n_experts=7)
train_gate(gate, X_gate, y, preds_train, X_val, y_val, preds_val)

# 5. 预测与评估
preds, weights = predict_ensemble(gate, X_test, preds_test)
```

## 架构

```
CARE 流水线:

  [35个技术指标] ──→ ┌─ Expert 1 (Global XGB) ─┐
                      ├─ Expert 2 (Pre-2020)  ─┤
                      ├─ Expert 3 (Post-2020) ─┤
                      ├─ Expert 4 (HiVol)     ──┤──→ 7个专家预测
                      ├─ Expert 5 (Bull)      ─┤
                      ├─ Expert 6 (Bear)      ─┤
                      └─ Expert 7 (Ridge)     ─┘
                                                   │
  [每日Rank IC] ──→ 20天滚动平滑 ──→ 能力信号(7维) ──┤
  [市场特征]    ──→ vol + trend   ──→ 市场上下文(2维) ──┤──→ 门控输入(44维)
  [原始指标]    ──→ 35 indicators ──→ 原始特征(35维)    ──┤
                                                        │
                                              ┌─────────┘
                                              ▼
                                    Gate: MLP(44→64→32→7)
                                              │
                                              ▼
                                   Softmax权重 × 专家预测
                                              │
                                              ▼
                                      集成预测 + 指标评估
```

## 消融设计

每次消融严格只变一个变量，其他保持不变：

| 变体 | 门控输入 | 专家池 | 变了什么 |
|------|---------|-------|---------|
| CARE Full | 7 RIC + 2 市场 + 35 原始 (44维) | 7 异质 | 基准 |
| w/o Competence | 2 市场 + 35 原始 (37维) | 7 异质 | 去掉能力信号 |
| w/o Het Experts | 7 RIC + 2 市场 + 35 原始 (44维) | 7 同质 | 换专家池 |
| w/ Explicit Regime | 无门控 | 7 异质 | 硬规则路由 |

## 目录结构

```
care/
├── care/                     # 核心库
│   ├── experts.py            # 异质/同质专家训练
│   ├── competence.py         # 滚动 RankIC 计算与门控输入组装
│   ├── gate.py               # 隐式市场门控网络
│   ├── evaluate.py           # 评估指标 (IC, RIC, IR, Sharpe)
│   └── ablation.py           # 完整消融流水线
├── example/
│   └── run_example.py        # 合成数据可运行示例
├── requirements.txt
├── README.md                 # English README
└── README_cn.md              # 中文 README
```

## 许可证

MIT License.
