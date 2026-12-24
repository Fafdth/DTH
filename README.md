# DTH · 低分辨率细粒度图像识别

从 CUB-200-2011 的 28 → 224 单视图 ViT-B/16 基线开始，逐步加入可学习部件和跨视图训练。推理时只输入一张低分辨率图像。项目参考 PCEN 和 PATP 的实验设置，模型为独立实现。论文报告值与本项目实测结果分开存放。

- [方法、假设与消融](docs/method.md)
- [数据集与评测协议](docs/protocol.md)
- [本次验证范围](docs/verification.md)
- [原论文对照表](references/reported.csv)　含 23 种方法，空单元格表示缺报。DSSD 使用 128 → 128。
- 核心入口在 [model.py](lrfgvc/model.py)、[losses.py](lrfgvc/losses.py) 和 [engine.py](lrfgvc/engine.py)。

## 1　集群快速开始

推荐 Linux、Python 3.12 和一张 NVIDIA GPU。先克隆项目，后续命令均在项目根目录执行。

```bash
git clone https://github.com/Fafdth/DTH.git
cd DTH
python -m venv .venv
source .venv/bin/activate
```

若已有支持 CUDA 的 PyTorch 环境，可直接激活已有环境，跳过上面的虚拟环境创建与激活步骤。新环境请先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装与驱动兼容的 PyTorch 2.4 以上的 2.x 版本，再安装其余依赖。

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

下载 [Google ImageNet-21K ViT-B/16](https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz) 和 [Caltech CUB-200-2011](https://data.caltech.edu/records/65de6-vp158)，校验后解压。遵循原数据和权重的使用条款。压缩包与权重合计约 1.6 GB，训练还需为解压和检查点预留空间。

```bash
python -m tools.prepare vit cub
```

计算节点无法联网时，在有网络的机器上准备好 `assets/`，将整个目录复制到集群的项目根目录。已有数据和权重可跳过下载，用 `export DATA_ROOT=/path/to/CUB_200_2011` 和 `export WEIGHTS=/path/to/ViT-B_16.npz` 指定位置。数据、权重和训练输出均不随仓库分发。

在分配到 GPU 的计算节点上运行。脚本遵循调度器设置的 `CUDA_VISIBLE_DEVICES`。第一步检查数据和权重加载，完成一次参数更新，确认打印的 `head_update` 大于 0 后再开始训练。

```bash
bash scripts/cub.sh smoke vit
bash scripts/cub.sh train vit
bash scripts/cub.sh eval vit
```

默认训练 50 轮，检查点写入 `runs/cub-28-vit/train/`，验证结果写入 `runs/cub-28-vit/val/evaluation.json`。在已有 `last.pt` 时可用 `bash scripts/cub.sh resume vit` 恢复。评估使用 `best.pt` 和内部验证集，官方测试留到第 3 节。保存结果后再次运行同一实验时，请用不同的 `OUT` 目录。

将 `vit` 换为 `local` 或 `paired` 可运行单视图部件模型或双视图候选方法。脚本允许用 `WORKERS` 修改数据加载进程数，默认值为 4。仅做 CPU 检查可运行 `DEVICE=cpu WORKERS=0 bash scripts/cub.sh smoke vit`。当前版本支持单进程单卡。

## 2　先跑可比的开发基线

默认从官方训练集分层留出约 10%，固定划分种子 243。CUB 的开发训练集为 5,394 张、验证集为 600 张。训练过程不在官方测试集上选模型。建议先跑以下四组，再根据验证结果决定是否扩展。默认仅打印命令，添加 `--run` 后执行。每个实验要使用新目录。

```bash
ROOT="${DATA_ROOT:-assets/CUB_200_2011}"
python -m tools.ablate --root "$ROOT" --cases vit local two_ce stable --seeds 1
python -m tools.ablate --root "$ROOT" --cases vit local two_ce stable --seeds 1 --run
```

以下 Python 命令默认使用 `assets/ViT-B_16.npz`，若使用自定义权重路径，在新训练或消融命令的 `--set` 之前加入 `--weights "$WEIGHTS"`。单个实验、恢复及诊断可分别运行。

```bash
python -m lrfgvc train --root "$ROOT" --config configs/paired.yaml --workers 4 --out runs/pilot
python -m lrfgvc train --root "$ROOT" --workers 4 --out runs/pilot --resume
python -m lrfgvc eval --root "$ROOT" --checkpoint runs/pilot/best.pt --out runs/pilot-val
python -m tools.diagnose --root "$ROOT" --checkpoint runs/pilot/best.pt --out runs/pilot-diagnosis.json
```

- `--resume` 从上一完整 epoch 的 `last.pt` 恢复优化器、配置和混合精度状态。按 epoch、样本路径和种子生成裁剪及顺序。相同设备和软件版本下便于对照，跨设备不保证位级一致。
- `--set` 可覆盖配置，放在命令末尾。例如 `--set low=56 second=56 shift=0.25 batch=4 accum=4 seed=2`。显存不足优先减小 batch 并增大 accum，保持每次更新 16 张源图。双视图有效输入数量为其两倍。最后不足一个微批的样本在训练时丢弃。
- `--config configs/vit.yaml` 为纯 ViT。`local.yaml` 为单视图部件模型。`paired.yaml` 为双视图候选方法。默认使用可用的单张 CUDA 卡，否则使用 CPU。可用 `--device cuda:1` 显式选择。
- 开发输出有 `metadata.json`、每轮的 `epoch-*.json`、`last.pt`、`best.pt`。模型权重和优化器状态较大，建议每个实验预留约 2 GB。确认磁盘充足后再批量执行。

## 3　锁定超参数后正式评测

下面以 CUB-S 28 → 224 为例。只在开发集上挑选配置。正式训练使用所有 5,994 张训练图、预定轮数的最终检查点，按不同种子独立重复。先运行一次单种子验证流程也可以。

```bash
for S in 1 2 3; do
  python -m lrfgvc train --root "$ROOT" --config configs/paired.yaml --workers 4 \
    --out "runs/full-$S" --set seed="$S" val_fraction=0
  python -m lrfgvc eval --root "$ROOT" --split test --workers 4 \
    --checkpoint "runs/full-$S/last.pt" --out "runs/test-$S"
done
python -m tools.compare runs/test-{1,2,3}/evaluation.json > runs/comparison.md
```

每次评估导出 Top-1、Top-5、各类准确率的宏平均、交叉熵与 `predictions.npz`。后者保存原图相对路径、真实标签、前五类和混淆矩阵（行为真值、列为预测，类别 ID 从零开始，映射在 evaluation.json）。比较工具只接受使用全部标准训练样本、双线性缩放、最终轮、官方测试划分的同配置结果。完整性检查不能替代人工核对数据来源、额外监督和各论文未公开的超参数。

## 4　跑完后怎样决策

先比较同一划分、种子、源图批量下的 `local → two_ce`，衡量增加第二视图的收益。再对照 `uniform`、`reference`、`permuted`、`stable`，检验权重是否有用。若只对单视图有提升却不能超过双视图分类，优先保留简单方案。控制预算后，至少在第二个数据集复核，再报告结论。
