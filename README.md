# TRACE

面向预训练心电基础模型的持续学习核心实现，支持 HuBERT-ECG 和 ECG-FM。

TRACE 通过冻结多分支特征扩展（FMSE）构建表征，在严格未来标签掩码下积累逐标签统计量，使用 Rank-TBR 求解解析分类器，并通过 LOR 校准分类决策阈值。

## 代码结构

| 文件 | 功能 |
|---|---|
| `model.py` | 特征组合、会话更新、校准与预测 |
| `backbone.py` | HuBERT-ECG 和 ECG-FM 骨干接口 |
| `features.py` | 心电先验、固定随机投影与多尺度波形特征 |
| `classifier.py` | 严格标签掩码、统计量更新与 Rank-TBR 求解 |
| `calibration.py` | LOR 阈值校准 |

## 环境配置

Python ≥ 3.10。在项目目录中安装核心依赖：

```bash
pip install -r requirements.txt
```

预训练模型需在其对应框架中加载，再通过 `HuBERTBackbone` 或 `ECGFMBackbone` 接入。数据预处理、预训练权重及完整实验流程由调用方提供。

## 输入格式

| 骨干 | 输入形状 | 典型输入 |
|---|---|---|
| HuBERT-ECG | `[batch, crops, crop_time × 12]` | `[B, 2, 6000]` |
| ECG-FM | `[batch, 12, 2500 × crops]` | `[B, 12, 5000]` |

- 导联顺序：`I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`。
- HuBERT-ECG 的每个切片按“时间 × 导联”展平；提取先验时沿时间轴拼接切片。
- `prior_fs` 应与输入恢复后的实际采样率一致，默认值为 100 Hz。
- 标签采用 `[batch, num_classes]` 多热矩阵；单标签任务也支持整数类别 ID。
- 输入默认使用 float32，并与模型位于同一设备。骨干始终保持冻结与评估模式。
