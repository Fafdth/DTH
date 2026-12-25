# 工程验证范围

## 范围

在 Linux CPU 上验证，Python 3.12.14、PyTorch 2.8.0+cpu、NumPy 2.3.5、Pillow 13.0.0、SciPy 1.17.0、PyYAML 6.0.3。验证环境没有可用的 NVIDIA GPU。CUDA 混合精度路径及其实际峰值显存尚未验证。

CUB 官方归档的 MD5 为 `97eceeb196236b17998738112f37df78`。Google 预训练 ViT-B/16 归档的 SHA-256 为 `ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d`。验证时已核对两项校验值。未将外部数据和权重打入代码包。

## 已运行

- **数据检查**。CUB 200 类、11,788 张，内部训练 5,394、验证 600、官方测试 5,794。官方测试集未用于训练、选参或模型评估。其他四个数据接口使用小型构造数据测试，尚未用对应完整原数据运行。RP-281 需准确的原始划分。
- **ViT-B/16 单次参数更新**。86,406,736 参数的部件模型，加载 ImageNet-21K 主干，默认双视图配置，微批量 4，累积 4 次。实际处理 16 张源图，11 张至少有一个部件得到正权重，损失有限且分类头权重确实改变。单个更新的训练正确率没有科研比较意义。
- **缩小模型完整一轮**。用随机初始化的 3 层 48 维骨干，输入 64、有效低清尺寸 28 与 56、微批量 12。449 次更新，因丢弃尾批共处理 5,388 张，600 张内部验证。重载最后检查点后验证 Top-1 与训练时一致，均为 1.67%。**第三视图工具** 也已跑通。该小模型只检验训练与评估链路，不作为方法效果证据。
- **冻结特征检查**。从开发训练集每类选 2 张图，按支持集均值中心化后，用单位化 ViT 特征计算类别原型。在开发验证集每类 1 张图上做最近原型分类。28 → 224 时基准 91/200，水平偏移 0.25 个低清像素并改变为反射边界后 92/200。22 张预测变化，2 张从对到错，3 张从错到对，17 张从一个错误类别变为另一个错误类别。该检查同时改变边界处理，不能单独归因于偏移。该结果仅用于诊断。
- 21 项 CPU 单元及集成测试通过，其中包括 TransFG 的图块步长、部件选择、对比损失、反向传播和启用 dropout 时的断点续训。重新加载旧版 DTH 的小模型检查点，在 600 张内部验证图上的前五类预测、混淆矩阵和验证指标与旧版一致。Ruff 静态检查通过。
- TransFG 已使用真实预训练权重与官方源码对照，并通过 CUB 单步参数更新检查。[对照设置与实测数据](transfg.md)
- DTH 接通 `TransFG/models/modeling.py` 后，与提交 `843a65c` 的低分辨率模型在同样的三张 CUB 开发训练图上对照。步长 12 和 16 的分类 logits 与各头图块索引均逐元素一致。步长 12 下，同一 dropout 种子的训练损失和所有参数梯度一致。用切换前训练并保存的三层 TransFG 检查点重新评估，600 张内部验证图的前五名排序逐图一致。
- 核对了 PCEN 表 2–5、PATP 表 1–2 和补充网页。合并后共有 53 行、23 个方法、229 个非空准确率。表格是论文报告值，项目没有逐一重训其中的外部方法。

## 可复查命令

```bash
python -m lrfgvc smoke --config configs/paired.yaml --root "$ROOT" --out runs/real-batch --set batch=4 accum=4
python -m tools.probe --root "$ROOT" --weights assets/ViT-B_16.npz
python -m lrfgvc train --config configs/paired.yaml --root "$ROOT" --workers 1 --out runs/check-epoch --set tiny=true size=64 short=76 middle=2 batch=12 accum=1 epochs=1 warmup=0
python -m lrfgvc eval --root "$ROOT" --checkpoint runs/check-epoch/last.pt --split val --out runs/check-val
python -m tools.diagnose --root "$ROOT" --checkpoint runs/check-epoch/last.pt --out runs/check-diagnosis.json
```

## 未完成的研究验证

ViT-B/16 全量多轮微调、同预算多种子消融、真实低清商品域、其他三个合成基准以及 CUDA 运行尚无实验结果。不能依据运行检查推断方法有增益。实验优先级和反证条件见方法文档。
