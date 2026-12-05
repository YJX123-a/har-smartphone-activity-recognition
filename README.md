# 基于智能手机多传感器数据的人体活动识别

> 深圳大学研究生课程《数据科学（03205）》期末论文配套代码
>
> 论文题目：**基于智能手机多传感器数据的人体活动识别：特征有效性与受试者层面泛化分析**

本仓库包含该论文的全部实验代码：数据读取与特征分组、五组受控实验、多层感知机
神经网络基线、以及论文 13 张插图的绘制脚本。文中的每一个数值都可由本仓库脚本
重新运行得到。

---

## 1. 研究问题

研究围绕「**特征—模态—模型—评估方式**」四个维度展开：

1. 561 维手工统计特征能支撑多高的识别精度？还需要更复杂的模型吗？
2. 加速度计与陀螺仪各自贡献多少？融合是否必要？
3. 特征冗余到什么程度？压缩到多少维仍能保持精度？
4. 官方划分本身就是跨受试者评估，模型的总体泛化是否稳健？个体层面是否存在
   被平均值掩盖的长尾失败？

## 2. 数据

数据集：UCI Machine Learning Repository — *Human Activity Recognition Using
Smartphones*（30 名受试者、6 类活动、50 Hz 三轴加速度与三轴角速度、10299 个
2.56 s 滑动窗口、561 维时域与频域特征）。

本仓库使用 Kaggle 镜像发布的扁平 CSV 版本（无需登录）：

```bash
mkdir -p data/raw
curl -L -o har.zip https://www.kaggle.com/api/v1/datasets/download/uciml/human-activity-recognition-with-smartphones
unzip har.zip -d data/raw      # 得到 train.csv / test.csv
```

- `data/raw/train.csv`：7352 行 × 563 列（561 特征 + `subject` + `Activity`）
- `data/raw/test.csv`：2947 行 × 563 列

> 该版本只提供已计算好的 561 维特征，不含 `Inertial Signals` 原始时序，
> 因此实验限定在特征级建模（论文 4.2 节已说明这一限制）。
> 数据文件体积较大，未纳入版本库。

## 3. 目录结构

```
.
├── src/
│   ├── utils.py          # 数据读取、特征按传感器/时频域分组、绘图风格
│   ├── experiments.py    # 实验 A–D：模型对比、模态消融、特征压缩、受试者评估
│   ├── deep_model.py     # 多层感知机（561→512→256→6）训练与早停
│   └── figures.py        # 生成论文全部 13 张插图
├── data/raw/             # 数据（需自行下载）
├── results/              # 运行后生成：metrics.json、mlp_metrics.json、tables/*.csv
└── figures/              # 运行后生成：fig01–fig13
```

论文正文（docx/PDF）与排版脚本随课程作业一并提交，不在本仓库内。

## 4. 复现

环境：Python 3.10+（本项目在 3.14 上验证），依赖见 `requirements.txt`。

```bash
pip install -r requirements.txt

python src/experiments.py    # 五组实验（CPU 约 1 分钟）→ results/
python src/deep_model.py     # 神经网络基线 → results/mlp_metrics.json
python src/figures.py        # 论文插图 → figures/
```

随机种子固定为 42。`HistGradientBoosting` 与 MLP 在不同平台上可能有 ±0.1 个
百分点以内的浮点差异。

## 5. 主要结果（官方测试集 2947 条）

| 模型 | 准确率 | 宏 F1 | 训练耗时 / s |
|---|---|---|---|
| 逻辑回归 | 95.55% | 95.54% | 2.39 |
| 支持向量机（RBF） | 95.49% | 95.40% | 2.58 |
| 随机森林（400 树） | 92.74% | 92.56% | 5.36 |
| 梯度提升树 | 93.38% | 93.32% | 23.11 |
| 多层感知机 | **96.40%** | **96.41%** | 26.1 |

| 特征模态 | 维数 | SVM 准确率 | RF 准确率 |
|---|---|---|---|
| 仅加速度 | 348 | 91.31% | 88.80% |
| 仅陀螺仪 | 213 | 80.49% | 82.15% |
| 融合 | 561 | **95.49%** | **92.74%** |

| 特征子集 | 维数 | SVM 准确率 |
|---|---|---|
| PCA-95% | 102 | 94.13% |
| Top-20 / 50 / 100 / 200 | 20 / 50 / 100 / 200 | 85.31% / 88.77% / 93.25% / 95.22% |
| 全部特征 | 561 | 95.49% |

受试者层面：官方划分为 21 训练 / 9 测试名受试者、两者无交集；六折分组交叉验证
（LR 95.20%±1.78、SVM 94.37%±2.16、RF 92.97%±3.84、GBT 94.84%±2.12）与
留一受试者验证（RF 93.57%±5.73，最差受试者 78.33%，30 人中 11 人低于 90%）
复现了总体精度，但揭示了显著的个体差异。

> 结论：官方划分已是跨受试者评估，总体泛化稳健；平均值却掩盖了长尾用户的
> 失败，HAR 研究应同时报告个体层面的性能分布。

## 6. 引用

```bibtex
@inproceedings{anguita2013public,
  title={A public domain dataset for human activity recognition using smartphones},
  author={Anguita, Davide and Ghio, Alessandro and Oneto, Luca and Parra, Xavier and Reyes-Ortiz, Jorge L},
  booktitle={ESANN},
  volume={3},
  pages={437--442},
  year={2013}
}
```

## 7. 许可

代码以 MIT License 发布；数据集版权归原作者，请遵循 UCI / Kaggle 的使用条款。
