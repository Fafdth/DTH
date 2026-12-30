# TransFG 低分辨率基线

本项目使用 He 等人在 AAAI 2022 发表的 TransFG 模型。模型代码取自 `TACJu/TransFG` 的提交 `9336fba46a4ac8ed2e33072c5f74ab459b114e4a`，包括 ViT-B/16、部件选择、对比损失和预训练权重加载。作者的 MIT 许可证随源码保存。[论文](https://arxiv.org/abs/2103.07976) · [固定版本的官方源码](https://github.com/TACJu/TransFG/tree/9336fba46a4ac8ed2e33072c5f74ab459b114e4a) · [本项目中的模型](../TransFG/models/modeling.py) · [许可证](../TransFG/LICENSE)

## 从官方源码开始修改

`TransFG/` 收录该提交的全部 13 个文件。DTH 的导入提交是 `df0723b`，当时的目录树 ID 为 `cb36e82d2e0755f223fc070016a3259ca83626a1`，与官方一致。目录中的使用说明、依赖清单、结构图和 MIT 许可证均来自作者。[官方说明](../TransFG/README.md) · [原始许可证](../TransFG/LICENSE)

| 训练入口 | 实际加载的模型 | CUB 数据处理 |
|---|---|---|
| 在 `TransFG/` 中运行 `train.py` | `TransFG/models/modeling.py` | `TransFG/utils/data_utils.py` 中的官方 448×448 裁剪 |
| 在 DTH 根目录运行 `bash scripts/cub.sh train transfg` | `TransFG/models/modeling.py` | `lrfgvc/data.py` 中的 28×28 降采样与 224×224 上采样 |

DTH 的 `lrfgvc/transfg/modeling.py` 负责衔接模型输出和混合精度训练。编码器、部件选择、分类头、权重加载和对比损失共用 `TransFG/models/modeling.py` 中的实现。切换前已完成验证的运行，可在项目根目录执行以下命令。它读取旧的最佳检查点，将新预测与先前保存的验证结果逐图核对。

```bash
bash scripts/cub.sh verify transfg
```

核验通过后，终端会分别列出正确和错误样本中每张图平均选中的不同图块数。每个头选择一个位置，两个头选中相同索引只计一次。新结果目录下的 `part_indices.npy` 按 `predictions.npz` 的图像顺序保存各头所选的图块索引，从零开始。两组均值可以用来提出假设。要判断重复选择对准确率的影响，需要在相同设置下做部件选择消融。

若从原版研究部件选择，可从 `TransFG/models/modeling.py` 的 `Part_Attention.forward` 开始阅读，接着看 `Encoder.forward` 如何把选中的图块送入末层。运行原版训练入口时，作者使用 PyTorch 1.5.1、torchvision 0.6.1，`train.py` 同时导入 NVIDIA Apex。现有低分辨率训练入口使用 DTH 根目录的依赖。

在 DTH 根目录执行下面命令，可以检查当前提交的源码目录树，并查看导入后对原版已跟踪文件的修改。

```bash
git rev-parse HEAD:TransFG
git diff df0723b -- TransFG/
```

## 模型和权重

- 配置采用官方 CUB 训练示例中的重叠图块。图块宽 16、步长 12，224×224 输入对应 18×18 个图块。前 11 层的注意力矩阵按原顺序相乘，每个头选出一个图块。最后一层处理分类标记和 12 个选中的图块。多个头可以选中相同位置。
- 从 Google ImageNet-21K 的 `ViT-B_16.npz` 加载图块嵌入、分类标记、位置嵌入、前 11 层和输出归一化参数。按官方方式将 14×14 的位置网格线性插值到 18×18。最后的部件编码层和下游分类头由当前训练种子初始化。
- 训练使用分类交叉熵及官方批内对比损失。相同标签鼓励特征方向一致，不同标签的余弦相似度超过 0.4 时受惩罚。日志中两项分别记为 `ce` 和 `contrast`。基线采用单视图、每批 16 张、每批一次更新。若改用微批量 8、梯度累积 2 次，每次更新仍处理 16 张图像，但每张图的对比对象限于本组 8 张。

## 选中图块的邻域融合消融

在 `configs/transfg.yaml` 的同一配置上，`part_pool=peak` 取每个头的最高分图块，`fixed` 与 `adaptive` 额外计算这个图块周围 3×3 有效图块的平均特征。边界只统计图像里的图块，均值包含中心。对每个头输出一个特征，等于中心特征乘以 `1-w` 加邻域均值乘以 `w`。分类标记单独送入末层。

- `transfg-fixed` 对所有头取 `w=0.5`。
- `transfg-adaptive` 从每个头的累计注意力取最高分和次高分，按两者差值除以最高分得到相对间隔。间隔最小的头取 `w=1`，最大的取 `w=0`，中间各头按名次等距赋权。并列取平均名次。每张图的各头平均权重均为 0.5。这个量表达一张图内各头的相对置信度。

两组均从生成基线时的同一份 ViT-B/16 预训练权重开始。默认沿用相同种子、划分、50 轮训练和按验证集 Top-1 选取最佳检查点的规则。已有基线结果时，在项目根目录顺次执行：

```bash
(
  set -e
  for model in transfg-fixed transfg-adaptive; do
    OUT="runs/cub-28-$model" bash scripts/cub.sh train "$model"
    OUT="runs/cub-28-$model" bash scripts/cub.sh eval "$model"
  done
)
```

训练和验证结果分别写入每个模型自己的 `train/` 和 `val/`。比较三组验证集的 `evaluation.json` 和逐图预测。用 `python -m tools.transfg_phase --checkpoint runs/cub-28-transfg-adaptive/train/best.pt` 可复查同一组采样偏移。比较稳定性时，对固定融合组也使用对应的最佳检查点。训练中断时用该模型专属的 `OUT` 和 `resume` 继续。

## 第二轮批量实验

保留 28→224、固定数据划分、相同预训练权重和 50 轮训练设置。每组在内部验证集选出最佳检查点。默认队列包含 7 组。

| 数据集 | 种子 | 方案 |
|---|---|---|
| CUB-S | 2 | 原始峰值、固定融合、注意力加权融合 |
| CUB-S | 3 | 原始峰值、固定融合 |
| Dog-S | 1 | 原始峰值、固定融合 |

注意力加权融合（`part_pool=attention`）借鉴 [Neighborhood Attention Transformer（CVPR 2023）](https://arxiv.org/abs/2204.07143) 的局部加权聚合思想。在 TransFG 每个头选中的峰值周围，用该头已有的累计注意力对 3×3 有效图块归一化加权，保留原来的 50% 峰值残差。注意力权重不参与反向传播，特征参与训练。固定融合的邻域是等权平均，两个方案用相同邻域、参数量和输入视图。选点、训练和推理均使用单张低清图。三组结果用于区分邻域聚合本身和局部加权的作用。

在项目根目录、原训练 Python 环境中运行：

```bash
bash scripts/run_transfg_round2.sh --weights /path/to/ViT-B_16.npz
```

脚本默认读取 `dataset/CUB_200_2011` 和 `dataset/dog`。可用 `--cub-root`、`--dogs-root` 指定其他位置。Dog-S 根目录应包含 `Images/` 以及官方的 `train_list.mat` 和 `test_list.mat`，后两份也可放在 `lists/`。如果 Dog-S 的数据检查失败，队列会继续运行 CUB-S 并记录跳过原因。补齐数据后重跑同一命令即可补跑。可用 `--dry-run` 仅检查数据和预训练文件并列出队列。

每组训练日志在对应的 `train.log`，终端会打印关键轮次与最佳验证结果。结果目录默认为 `runs/transfg-round2/`。重跑同一命令会加载已完成的验证结果，从最近写完的完整轮次恢复中断的训练，并继续执行待跑任务。若进程在第一次保存检查点之前中断，可用一个新的 `--out` 目录重新开始该批实验。正常结束时，`results.zip` 包含汇总表、验证报告、逐图预测和逐轮指标。逐图预测可用于计算同一验证图片上的配对变化。若原始 seed=1 的验证结果仍在默认目录，也会收进压缩包的 `previous/`。检查点和数据留在原目录。

## 第三轮跨分辨率蒸馏

借鉴 [ViMD（IEEE Signal Processing Letters 2025）](https://doi.org/10.1109/LSP.2025.3563441) 从较清晰视图向低清学生传递特征的做法，使用固定融合 TransFG 作为教师和学生。教师的有效分辨率为 56，学生为 28。两幅训练视图来自同一次随机裁剪与翻转，经双线性插值放大到 224。相同的网格索引对应原裁剪中的相同区域。学生只用 28 视图计算原版分类与对比损失，部署仍只需要学生权重和一张低清图。

| CUB-S 运行组 | 种子 | 训练 |
|---|---|---|
| 教师 | 1 | 56→224 固定融合，取内部验证 Top-1 最高的权重 |
| 分类输出蒸馏 | 2、3 | 28→224 固定融合学生。教师冻结，用温度 2、权重 0.5 的 KL 蒸馏 |
| 对应部件蒸馏 | 2、3 | 在同样的分类输出蒸馏上增加权重 0.25 的空间特征余弦距离 |
| 错配部件对照 | 2 | 对教师的目标部件循环移一位，其余设置和对应部件组相同 |

部件蒸馏使用冻结教师前 11 层累计注意力的峰值作为位置。以该位置为中心，对师生各自末层前的同一片 3×3 有效图块做均值，再计算特征方向差异。只有教师分类正确的训练样本启用该项。错配组保持教师的部件特征集合、遮罩和损失系数，以测试空间对应是否提供额外收益。训练日志分别记录 `kd`、`kd_parts` 和教师正确率。学生报告记录教师权重摘要、训练轮次和有效分辨率。

```bash
bash scripts/run_transfg_round3.sh --weights /path/to/ViT-B_16.npz
```

默认数据根为 `dataset/CUB_200_2011`。运行中会打印关键轮次和最佳验证 Top-1，完整日志在各组 `train.log`。最终生成 `runs/transfg-round3/results.zip`，内有验证报告、逐轮指标、逐图预测和新旧对照汇总。若第二轮报告仍在 `runs/transfg-round2`，同种子、划分、预训练来源和训练参数均匹配时，脚本会自动读取固定融合对照。可用 `--baseline` 传入其他目录。重跑命令会复用已完成结果，并从完整检查点恢复中途停止的组。教师只在训练及恢复学生训练时使用，单独评估学生可运行常规的 `python -m lrfgvc eval`。

### 第四轮跨数据集复验

```bash
bash scripts/run_transfg_round3.sh --follow-up --weights /path/to/ViT-B_16.npz
```

在 CUB-S 上复用第三轮的教师和 seed=3 两种学生，只补跑 seed=3 的错配部件组。Dog-S 上使用官方训练图的同一内部划分，训练 seed=1 的 56→224 教师，再训练分类输出蒸馏、对应部件、错配部件三组 28→224 学生。所有设置沿用第三轮。同种子的固定融合基线默认从 `runs/transfg-round2` 读取。

脚本从 `runs/transfg-round3` 读取已完成的 CUB-S 验证结果和教师权重。Dog-S 数据根默认是 `dataset/dog`，可用 `--dogs-root` 指定。新增的五组结果与复用对照一同打包到 `runs/transfg-round4/results.zip`，汇总表单列 `Parts − shuffled`。Dog-S 若缺数据，CUB-S 仍会运行，错误原因写进汇总。可用 `--dry-run` 检查数据和任务队列。

### 第五轮 Dog-S 三种子配对复验

```bash
bash scripts/run_transfg_round3.sh --repeat-dogs --weights /path/to/ViT-B_16.npz
```

主比较是在同一批 1,200 张开发验证图上，对应部件蒸馏相对错配部件蒸馏的 Top-1 差值。次要比较是对应部件相对仅分类输出蒸馏和无蒸馏固定融合的差值。每个学生种子都单独选取验证 Top-1 最高的轮次。汇总表逐种子列出结果，并报告三个种子的平均配对差值及正增益种子数；缺少某一对照时，该项均值显示为 `incomplete`。

批任务复用第四轮的 56 教师和三个 seed=1 学生结果。seed=2 和 seed=3 各训练四组 28 学生，依次为固定融合、仅分类输出蒸馏、对应部件蒸馏、错配部件蒸馏。沿用同一教师检查点、数据划分和训练参数。保留 `runs/transfg-round4/dogs/`（含教师的 `train/best.pt`）及第二轮的 seed=1 固定融合验证结果。可用 `--previous` 和 `--baseline` 分别指定第四轮和第二轮的批任务根目录。相同命令可继续未完成的队列，默认归档到 `runs/transfg-round5/results.zip`。

### 第六轮部件汇聚与全图汇聚

```bash
bash scripts/run_transfg_round3.sh --pool-targets --weights /path/to/ViT-B_16.npz
```

本轮检验教师选区在去掉逐头配对后是否仍能提供更好的训练目标。跨分辨率教师监督借鉴 ViMD，特征汇聚借鉴细粒度分类中对局部描述子进行无序汇聚的思路。这里使用一阶均值，原始 Bilinear CNN 使用二阶统计量。[ViMD，IEEE SPL 2025](https://doi.org/10.1109/LSP.2025.3563441) · [Bilinear CNN，ICCV 2015](https://doi.org/10.1109/ICCV.2015.170)

| 学生组 | 计算师生余弦距离前，各自如何汇成一个向量 |
|---|---|
| `pooled-grid` | 对同一层的所有空间图块取均值，排除 CLS |
| `pooled-parts` | 沿用对应部件组中教师选择的 12 个邻域。师生各自在这些位置取 3×3 有效图块均值，再对 12 个向量平均。保留重复或重叠邻域的权重 |

两个新增组使用与对应部件组相同的教师、温度、分类输出蒸馏和 0.25 特征损失权重。教师预测正确时启用特征损失。测试使用单张 28→224 学生输入。每组按内部验证 Top-1 选择轮次。

队列新增 10 组训练，覆盖 CUB-S 种子 2、3 和 Dog-S 种子 1、2、3。保留第二至五轮的 `runs/transfg-round*` 目录，复用教师、仅分类输出蒸馏及逐部件对应的对照。队列可用同一命令续跑。输出为 `runs/transfg-round6/results.zip`。汇总表分别列出各数据集的配对差值及种子均值。

首要比较为 `pooled-parts − pooled-grid`，衡量教师选区加权相对全图均匀汇聚的作用。其次比较 `pooled-parts − parts`，衡量先汇聚再匹配相对逐头匹配的作用。若两个数据集都缺少选区优势，优先保留较简单的全图汇聚作为后续对照。

### 第七轮 Car-S 与 Nabird-S 跨数据集复验

```bash
bash scripts/run_transfg_round3.sh --transfer --weights /path/to/ViT-B_16.npz
```

沿用 28→224 学生和同裁剪 56→224 教师的开发协议。Car-S 和 Nabird-S 分别从同一份预训练模型训练各自的教师和学生。每个数据集有一个 seed=1 的固定融合教师，以及 seed=1、2 各四个学生，共 18 次训练。

| 学生 | 图块选择与训练监督 |
|---|---|
| `peak` | 原版 TransFG 的峰值选点，在本项目的低分辨率训练协议下微调 |
| `fixed` | 固定邻域融合，使用分类损失和 TransFG 对比损失 |
| `pooled-grid` | 在 fixed 上加入分类输出蒸馏和全图图块均值蒸馏 |
| `parts` | 在 fixed 上加入相同的分类输出蒸馏，在教师选区逐部件计算特征距离 |

首要比较为同种子的 `parts − pooled-grid`。两组使用同一冻结教师，检验逐部件监督相对全图监督的增益。另外报告 `parts − fixed` 和 `parts − peak`。单独列出两个数据集各自的逐种子差值和均值。实验沿用 50 轮训练和内部验证 Top-1 选轮规则。正式测试另行运行。[数据划分和目录格式](protocol.md)

默认读取 `dataset/car` 和 `dataset/nabirds`。使用 `--cars-root` 和 `--nabirds-root` 可分别指定数据根目录。加上 `--dry-run` 可核对数据和队列。训练中断后可以原命令重启，最终归档到 `runs/transfg-round7/results.zip`。

### 第八轮分类输出解耦蒸馏

```bash
bash scripts/run_transfg_round3.sh --decouple --weights /path/to/ViT-B_16.npz
```

使用 Car-S 和 Nabird-S 第七轮的冻结教师，每个数据集沿用 seed=1、2 和原验证划分。对同一固定融合学生进行两因素消融。

| 分类输出监督 | 仅分类输出蒸馏 | 加全图特征蒸馏 |
|---|---|---|
| 普通 KL | `logits`（新训练） | `pooled-grid`（复用） |
| 解耦 KL | `dkd`（新训练） | `pooled-grid-dkd`（新训练） |

沿用 ViMD 的较清晰视图监督低清学生思路，引入 Zhao 等人的 DKD，分别匹配“真类与其余类”的二分类分布和“其余类内部”的条件分布。普通 KL 中第二项的系数为 1 减去教师软分布的真类概率。这里将两项系数都固定为 1，温度 2、输出蒸馏总损失的外部系数 0.5 与之前一致。该取值用来单独检验解除耦合后的效果。解耦后的实际梯度强度可能改变。分类输出监督作用于所有训练图，原全图特征项仍只在教师预测正确时启用，权重为 0.25。推理使用单个 28→224 学生。[DKD，CVPR 2022](https://doi.org/10.1109/CVPR52688.2022.01165) · [作者代码](https://github.com/megvii-research/mdistiller) · [ViMD，IEEE SPL 2025](https://doi.org/10.1109/LSP.2025.3563441)

首要比较是 `pooled-grid-dkd − pooled-grid` 的同种子验证 Top-1 差值。`dkd − logits` 检验移除特征项后效果是否仍存在，`pooled-grid-dkd − dkd` 衡量解耦蒸馏下全图特征项的增量。保留 `runs/transfg-round7/{cars,nabirds}/`（包括各自教师的 `train/best.pt`）。使用 `--previous` 可指定第七轮批任务根目录。一次命令复用 18 组历史结果并新训练 12 个学生。最终归档为 `runs/transfg-round8/results.zip`。

### 第九轮 CUB-S 与 Dog-S 解耦蒸馏复验

```bash
bash scripts/run_transfg_round3.sh --repeat-dkd --weights /path/to/ViT-B_16.npz \
  --rp281-root dataset/RP_281
```

沿用第八轮的冻结 56 教师、单视图 28 学生、固定邻域融合、温度 2、解耦两项权重 1 和 50 轮验证选轮规则。CUB-S 使用种子 2、3，Dog-S 使用种子 1、2、3。每个种子新训练 `dkd` 和 `pooled-grid-dkd`，共 10 个学生。第八轮在不同数据集上测试过相同方法，复验前固定全部参数。[DKD，CVPR 2022](https://doi.org/10.1109/CVPR52688.2022.01165)

首要比较为 `dkd − logits`，检验仅替换分类蒸馏项时的验证 Top-1 收益。配套比较为 `pooled-grid-dkd − pooled-grid` 和 `pooled-grid-dkd − dkd`，分别衡量加入特征项后解耦的收益，以及解耦后特征项的增量。单列各数据集每个种子的差值及均值。保留 `runs/transfg-round2` 至 `runs/transfg-round6` 的历史结果，尤其是第三轮 CUB 教师、第四轮 Dog 教师的 `train/best.pt` 和第六轮全图对照的验证文件。可使用 `--previous` 指定包含第 3 至 6 轮批目录的父目录，`--baseline` 指定第 2 轮目录。结果写入 `runs/transfg-round9/results.zip`。

可选的 `--rp281-root` 使用已有的严格数据读取器检查 `rp281.csv`、图像路径、类别及训练与测试计数，并将状态写入归档的 `rp281-manifest.json`。清单缺失时标为 `pending`，两个蒸馏队列继续运行。`manifest_checked` 表示通过工程检查，原始官方划分的来源仍需核实。RP-281 的 56→224 实验单独进行。

### 第十轮锁定基线的正式测试

```bash
bash scripts/run_transfg_round3.sh --official --weights /path/to/ViT-B_16.npz \
  --rp281-root dataset/RP_281
```

CUB-S、Dog-S、Car-S、Nabird-S 各自使用完整官方训练划分，`val_fraction=0.0`，学习率等设置沿用 `configs/transfg.yaml`。每个数据集首先从 ViT-B/16 预训练权重训练一个 seed=1 的 56→224 固定邻域教师。以第 50 轮 `last.pt` 为两个蒸馏组的共同教师，训练用的批量、采样规则与前几轮一致。所有模型只用固定的最后一轮权重在官方测试集生成预测。学生推理仅需单张 28→224 输入。

| 学生组 | 训练设定 |
|---|---|
| `peak` | 原 TransFG 峰值选点与分类、对比损失，作同协议基础对照 |
| `logits` | 固定邻域融合和普通分类输出 KL |
| `dkd` | 与 logits 同一教师和融合方式，换成解耦分类输出 KL，温度 2，两项权重均为 1，外部权重 0.5 |

每组学生使用种子 1、2、3，共 4 个教师和 36 个学生。首要比较是同数据集同种子的 `dkd − logits`。另报 `dkd − peak` 反映完整配方相对原始选点的差值。56 教师的测试成绩单列。三种子标准差反映固定教师下学生训练的波动。

默认输出目录 `runs/transfg-round10`。复跑同一命令可以恢复检查点并复用完成的测试。归档 `results.zip` 收录测试报告、逐图预测、每轮训练指标和配对差值。每个数据集三组学生分别生成 `*-published.md`，通过 `tools.compare` 核查训练划分、最终轮、测试样本数与配置一致性，再按对应输入口径列出论文报告值和本地三种子均值、样本标准差。对照时须披露 56 教师视图和具体退化流程。[PCEN](https://doi.org/10.1016/j.patcog.2026.114331) · [PATP](https://doi.org/10.1109/ICASSP55912.2026.11460740)

若传入 `--rp281-root`，程序启动时单独写出 `rp281-manifest.json`。已有清单走严格校验。缺清单时记录目录与标注文件线索。若根目录或一层子目录中只有一对明确命名的 train/test 目录，程序按现有类别子目录整理文件并校验 281 类、8,295 张训练图和 4,821 张测试图。通过后仅在输出目录生成候选 CSV，状态为 `candidate_needs_provenance`。正式开展 RP-281 的 56→224 实验仍需核实原始类别与划分出处。格式有歧义或计数有误时保留诊断，四个数据集的队列继续运行。

## 训练协议

官方 CUB 示例从原图缩放到 600×600 后裁剪到 448×448。本项目使用 DTH 的低分辨率流程，先缩放短边到 256，训练随机裁剪、验证中心裁剪 224，再用双线性插值降到 28×28 并上采样到 224×224，像素归一化到 [-1, 1]。模型采用官方默认 dropout 0.1。训练使用 PyTorch 原生混合精度和 DTH 的 SGD 调度，50 轮、预热 5 轮、学习率 0.03、权重衰减 0.0001。部件选择的矩阵乘法及对比损失使用 FP32。[默认配置](../configs/transfg.yaml) · [数据协议](protocol.md)

运行 `bash scripts/cub.sh train transfg` 会使用 5,394 张开发训练图和 600 张内部验证图。运行 `bash scripts/cub.sh eval transfg` 会读取准确率最高的验证检查点，在同一批 600 张图上评估。正式对照时，在配置确定后使用全部 5,994 张官方训练图，按预定轮数训练，用最终检查点评估 5,794 张官方测试图。PCEN 表 3 和 PATP 表 2 在 CUB-S 的 28 → 224 设置下列出的 TransFG Top-1 为 **76.75%**。[正式评测命令](../README.md) · [论文数据](../references/reported.csv)

## 对照验证

在 PyTorch 2.8.0 CPU、FP32 下，将同一份 Google 权重分别加载到固定版本的官方源码和本实现。开发训练集按 DTH 的顺序取索引 0、1、27，标签为 0、0、1，使用中心裁剪生成三个测试输入。验证使用的是训练划分里的图像。

| 检查项 | 实测结果 |
|---|---|
| 相同初始化种子 243，加载权重后的模型状态 | 两种步长下各 200 个状态张量逐元素相同 |
| 步长 12 和 16，评估模式 | 每个头选中的图块均一致，分类 logits 最大绝对差均为 0 |
| 步长 12，训练模式，两边使用 dropout 种子 22 | 总损失均为 5.382442，所有参数梯度的最大绝对差为 0 |
| 实际训练入口，CUB 开发训练图、微批量 2、一次 SGD 更新 | 交叉熵 5.308724，对比损失 0.040120，分类头权重最大改变量约 1.99×10⁻⁷ |
| 3 层、48 维的小型 TransFG，CUB 上完整训练一轮 | 微批量 16，实际处理 5,392 张图，完成 337 次更新。重载检查点后 600 张内部验证图的 Top-1、Top-5 和交叉熵全部一致 |

这些数值验证模型移植和训练入口。GPU 运行及完整训练后的准确率由集群实验测量。[工程验证记录](verification.md)
