# DTH · 低分辨率细粒度图像识别

主基线采用 TransFG 作者发布的 ViT-B/16 模型代码。默认在 CUB-200-2011 上把图像裁剪后降到 28×28，再放大到 224×224 进行训练和推理。同一套数据加载和验证流程也支持普通 ViT、DTH 单视图部件模型和双视图模型。

- [TransFG 完整官方源码与作者使用说明](TransFG/README.md)　原版训练入口在 `TransFG/train.py`，模型在 `TransFG/models/modeling.py`。DTH 的低分辨率入口也直接调用这个模型文件，导入提交 `df0723b` 保存了官方原版。
- [TransFG 的源码来源、配置和验证结果](docs/transfg.md)
- [方法、假设与消融](docs/method.md)
- [数据集与评测协议](docs/protocol.md)
- [本次验证范围](docs/verification.md)
- [原论文对照表](references/reported.csv)　含 23 种方法，空单元格表示缺报。DSSD 使用 128 → 128。
- 核心入口在 [model.py](lrfgvc/model.py)、[losses.py](lrfgvc/losses.py) 和 [engine.py](lrfgvc/engine.py)。

## 1　集群快速开始

推荐 Linux、Python 3.12 和一张 NVIDIA GPU。已有 DTH、数据集和权重时，从**旧 DTH 项目根目录**运行下面几行。新代码和新实验输出会放入同级的 `DTH-transfg` 目录。

```bash
DTH_PREVIOUS_ROOT="$(pwd -P)"
git clone https://github.com/Fafdth/DTH.git ../DTH-transfg
cd ../DTH-transfg
export DATA_ROOT="$DTH_PREVIOUS_ROOT/dataset/CUB_200_2011"
export WEIGHTS="$DTH_PREVIOUS_ROOT/assets/ViT-B_16.npz"
```

激活原来跑 DTH 的 Python 环境即可。首次安装时，先克隆仓库并进入项目根目录，选择与驱动兼容的 CUDA 版 PyTorch 2.x（至少 2.4），再安装其余依赖。[PyTorch 安装指引](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

第一次准备资源时，下面的命令下载并校验预训练权重和数据。已有资源的集群可以直接进行下一步。[Google ImageNet-21K ViT-B/16](https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz) · [Caltech CUB-200-2011](https://data.caltech.edu/records/65de6-vp158)

```bash
python -m tools.prepare vit cub
```

计算节点离线时，可在登录节点准备资源，通过共享盘上的 `DATA_ROOT` 和 `WEIGHTS` 使用。未设置环境变量时，启动脚本依次查找 `dataset/CUB_200_2011`、`assets/CUB_200_2011`，从 `assets/ViT-B_16.npz` 读取权重。

在分配到 GPU 的计算节点上运行。脚本遵循调度器设置的 `CUDA_VISIBLE_DEVICES`。第一步检查数据和权重加载，完成一次参数更新，确认打印的 `head_update` 大于 0 后再开始训练。

```bash
bash scripts/cub.sh smoke transfg
bash scripts/cub.sh train transfg
bash scripts/cub.sh eval transfg
```

默认训练 50 轮，检查点写入 `runs/cub-28-transfg/train/`，验证结果写入 `runs/cub-28-transfg/val/evaluation.json`。中断后，运行 `bash scripts/cub.sh resume transfg` 从上一完整轮的 `last.pt` 恢复。评估使用 `best.pt` 和内部验证集。重新训练时，用新的 `OUT` 指定输出目录。

已有旧版 TransFG 的 `train/best.pt` 和 `val/predictions.npz` 时，运行 `bash scripts/cub.sh verify transfg`。脚本使用同一个检查点，在新的 `val-source-*` 目录写入评估结果，并按图像路径、标签和前五名排序核对先前的验证输出。

`bash scripts/cub.sh train vit` 在相同划分上训练普通 ViT，可作为对照。另有 `local` 和 `paired` 两种 DTH 模型。脚本使用单进程单卡，默认 4 个数据加载进程，可用 `WORKERS` 调整。CPU 检查可运行 `DEVICE=cpu WORKERS=0 bash scripts/cub.sh smoke transfg`。

## 2　DTH 部件与双视图消融

默认从官方训练集分层留出约 10%，固定划分种子 243。CUB 的开发训练集为 5,394 张、验证集为 600 张。训练过程不在官方测试集上选模型。建议先跑以下四组，再根据验证结果决定是否扩展。默认仅打印命令，添加 `--run` 后执行。每个实验要使用新目录。

```bash
ROOT="${DATA_ROOT:-assets/CUB_200_2011}"
WEIGHTS="${WEIGHTS:-assets/ViT-B_16.npz}"
python -m tools.ablate --root "$ROOT" --weights "$WEIGHTS" --cases vit local two_ce stable --seeds 1
python -m tools.ablate --root "$ROOT" --weights "$WEIGHTS" --cases vit local two_ce stable --seeds 1 --run
```

以下 Python 命令默认使用 `assets/ViT-B_16.npz`，若使用自定义权重路径，在新训练或消融命令的 `--set` 之前加入 `--weights "$WEIGHTS"`。单个实验、恢复及诊断可分别运行。

```bash
python -m lrfgvc train --root "$ROOT" --weights "$WEIGHTS" --config configs/paired.yaml --workers 4 --out runs/pilot
python -m lrfgvc train --root "$ROOT" --workers 4 --out runs/pilot --resume
python -m lrfgvc eval --root "$ROOT" --checkpoint runs/pilot/best.pt --out runs/pilot-val
python -m tools.diagnose --root "$ROOT" --checkpoint runs/pilot/best.pt --out runs/pilot-diagnosis.json
```

- `--resume` 从上一完整 epoch 的 `last.pt` 恢复优化器、配置和混合精度状态。按 epoch、样本路径和种子生成裁剪及顺序。相同设备和软件版本下便于对照，跨设备不保证位级一致。
- `--set` 可覆盖配置，放在命令末尾。例如双视图 DTH 可用 `--set low=56 second=56 shift=0.25 batch=4 accum=4 seed=2`。训练会丢弃不足一个微批量的尾批。TransFG 的对比损失使用当前微批量中的图像配对，改变 `batch` 时应记录实际值。
- 开发输出有 `metadata.json`、每轮的 `epoch-*.json`、`last.pt`、`best.pt`。模型权重和优化器状态较大，建议每个实验预留约 2 GB。确认磁盘充足后再批量执行。

## 3　锁定超参数后正式评测

下面以 TransFG 在 CUB-S 上的 28 → 224 实验为例。只在开发集上挑选配置。正式训练使用所有 5,994 张训练图、预定轮数的最终检查点，按不同种子独立重复。

```bash
ROOT="${DATA_ROOT:-assets/CUB_200_2011}"
WEIGHTS="${WEIGHTS:-assets/ViT-B_16.npz}"
for S in 1 2 3; do
  python -m lrfgvc train --root "$ROOT" --weights "$WEIGHTS" --config configs/transfg.yaml --workers 4 \
    --out "runs/transfg-full-$S" --set seed="$S" val_fraction=0
  python -m lrfgvc eval --root "$ROOT" --split test --workers 4 \
    --checkpoint "runs/transfg-full-$S/last.pt" --out "runs/transfg-test-$S"
done
python -m tools.compare runs/transfg-test-{1,2,3}/evaluation.json > runs/transfg-comparison.md
```

每次评估导出 Top-1、Top-5、各类准确率的宏平均、交叉熵与 `predictions.npz`。后者保存原图相对路径、真实标签、前五类和混淆矩阵（行为真值、列为预测，类别 ID 从零开始，映射在 evaluation.json）。比较工具只接受使用全部标准训练样本、双线性缩放、最终轮、官方测试划分的同配置结果。完整性检查不能替代人工核对数据来源、额外监督和各论文未公开的超参数。

## 4　跑完后怎样决策

先比较同一划分、种子、源图批量下的 `local → two_ce`，衡量增加第二视图的收益。再对照 `uniform`、`reference`、`permuted`、`stable`，检验权重是否有用。若只对单视图有提升却不能超过双视图分类，优先保留简单方案。控制预算后，至少在第二个数据集复核，再报告结论。
