# Img2Brep

从单张图片重建 B-Rep，并构建来源可追溯的 CAD–图像配对数据。研究记录、数据、权重与逐对象结果保存在代码仓库外。

灰模单图重建使用发布版 HoLa SVR 和两轮 DPO。冻结 DINOv2 的全局 CLS 投影到 256 维，与每个面的 768 维特征拼接，经过 24 层 Transformer 预测噪声。DDPM 采样后由发布版 VAE 解码，OCC 构造 STEP。

## 环境安装

RTX 4090 本机已验证 Python 3.10、PyTorch 2.4.1 / CUDA 12.4、PythonOCC 7.8.1 API 系列。`environment.yml` 固定基础环境，Python 依赖统一在 `pyproject.toml` 声明。

```bash
git clone https://github.com/YuXingyao000/myhola.git Img2Brep
cd Img2Brep
conda env create -f environment.yml
conda activate img2brep
python -m pip install --no-build-isolation -e '.[dev]'
pre-commit install
```

已有环境可继续使用原名称；本轮没有重装，新建环境流程尚未从空环境复验。CUDA 扩展需要与 PyTorch 匹配的 CUDA toolkit 和 C++ 编译器。

RTX 5090 服务器已验收 PyTorch 2.8.0 / CUDA 12.8、PythonOCC 7.8.1 API 系列。重建时使用独立步骤：

```bash
conda create -n img2brep -c conda-forge python=3.10 pythonocc-core=7.8.1 pip
conda activate img2brep
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
python -m pip install --no-build-isolation -e '.[dev]'
pre-commit install
```

## 灰模 SVR 的数据与训练

DeepCAD v7 训练清单含 46,627 件 7–30 面 CAD。每件读取 `imgs.npz["svr_imgs"][0]` 和同一 rotation 0 的 GT latent 均值，随机复制并排列成 30 个 slot。偏好池有 42,037 对，每个 winner/loser 都是原版 SVR 采样后、去重前的 latent。训练中用固定 validation100 算 GT 去噪损失，下游在完整 validation 的 3,505 件上每图采样一次。复用历史评估协议（原版 VAE、`recover_v1`），发布模型、首轮 DPO、两轮 DPO 的原生合法 solid 分别为 2,724、3,093、3,131 件。

两个训练入口默认使用同一份偏好清单和 GT 缓存（`diffusion/preference_data/20261020T134930Z`），并从本地 torch.hub 读取 `dinov2_vitl14_reg` 源码。DINO 权重来自完整发布 SVR checkpoint。每轮用 8 卡、每卡 8、seed 42、FP32、Adam、lr 1e-5、梯度 norm 裁剪 1.0，训练 5,000 步。第二轮加载第一轮 policy，reference 始终固定为发布 SVR，并重新建立 Adam。

```bash
svr_first="${IMG2BREP_RUNS_ROOT:-/mnt/d/hola_runs}/diffusion_preference_svr/$(date -u +%Y%m%dT%H%M%SZ)"
python -m src.train --config-name train_diffusion_preference trainer.run_dir="$svr_first" &&
python -m src.train --config-name train_diffusion_preference_continue \
  "model.init_preference_checkpoint='$svr_first/weights/steps/step=00005000.ckpt'"
```

训练数据和模型权重路径可在 Hydra 配置中覆盖。复用 2026-10-30 布局调整前的第一轮 checkpoint 做第二轮初始化时，先用 `python tools/migrate_checkpoint.py OLD.ckpt NEW.ckpt` 将数据溯源路径写到新文件。直接推理可读取归档原件。

去噪主干见 [SVRDenoiser](src/models/diffusion/denoiser.py)，DPO 公式见 [diffusion_dpo_loss](src/models/diffusion/losses.py)。[PreferenceDiffusion.forward](src/models/diffusion/preference.py) 把独立 GT 的 epsilon MSE 与同图 winner/loser 的 DPO loss 相加（β=20，权重=1）。整理前的照片、逐层 cross-attention、拓扑与几何辅助实验保存在 Git 提交 `1a42dbca`。

灰模研究的两个四卡实验共用相同的 rotation-0 GT。Loop 用 `train_diffusion_loop_svr` 和首轮 DPO checkpoint，在 policy 的第 7–18 层共执行三遍，冻结 reference 仍走 24 层。纯 GT Flow Matching 用 `train_diffusion_flow_svr` 从发布版 24 层 SVR 初始化，训练直线路径速度，推理用 `--flow-weights <checkpoint>`，固定 32 次 Euler 网络调用。实验协议与指标在 `/mnt/d/hola_research/diffusion/svr_flow_loop_20261130/`。

### 当前保留的 VAE 代码入口

保留方案集中在 `main`；下表中的模型独立选择，不会互相叠加。模型训练状态和质量结论以各自运行记录为准。

| 方案 | 训练配置 | 主要源码 |
|---|---|---|
| 原 HoLa light | `train_vae`，显式 `model=vae_light` | [legacy.py](src/models/vae/legacy.py) |
| 小 owner | [train_vae_hola_owner.yaml](configs/train_vae_hola_owner.yaml) | [hola_owner.py](src/models/vae/hola_owner.py) |
| 保留的大 owner，width/geometry_dim=1024 | [train_vae_hola_owner_wide.yaml](configs/train_vae_hola_owner_wide.yaml) | 同一 owner 实现，所有候选先交流、之后选边 |
| 仅 Encoder 增加 pcurve 输入 | [train_vae_pcurve_input.yaml](configs/train_vae_pcurve_input.yaml) | [pcurve_input.py](src/models/vae/pcurve_input.py)、[Dataset](src/datasets/pcurve_input.py) |

pcurve 输入使用 `native_pcurve_v4` sidecar；生成器是 [native_pcurve.py](src/preprocess/native_pcurve.py)，原生 coedge 数据工具是 [extract_coedge_topology.py](src/preprocess/extract_coedge_topology.py)。这些离线工具不改变原始 NPZ。

2026-11-26 整理时，弃用的结构实验保存于 `archive/pr-consolidation-20261126/pr-<编号>` tag，对应 PR 已关闭归档。权重和评估数据保留；复现旧实验使用对应 tag 与 run 的 metadata，不用当前同名文件猜测旧结构。完整索引在 `/mnt/d/hola_research/pr_worktree_audit_20261126/README.md`。

新运行默认写入 `${IMG2BREP_RUNS_ROOT:-/mnt/d/hola_runs}/<exp_name>/<UTC timestamp>/`。已有 `hola_runs`、`hola_research`、`hola_archive` 目录保留；新启动使用 `IMG2BREP_RUNS_ROOT`，原 `HOLA_RUNS_ROOT` 需更新。`trainer.output_dir` 是根目录，`trainer.run_dir` 是完整 run 路径。

run 分设 `weights/`、`logs/`、`wandb/`、`raw_predictions/`、`visualizations/`、`metadata/`。用 `trainer.resume_from_checkpoint` 恢复优化器和步数；权重初始化创建新 run。新 W&B project 为 `img2brep`，旧 run 若继续使用原 project / ID，显式 override。

2026-10-30 调整过包和资产路径，复用旧记录时先确认路径；需要恢复旧配置时可先运行 `python tools/migrate_checkpoint.py OLD.ckpt NEW.ckpt --dry-run`，保留原权重。

## 单图推理

使用最终 policy 和同源发布 SVR（含冻结 DINO 与 VAE），传入一张灰模 RGB 图。按历史清单重放时以 CAD ID 命名输入图片，采样 seed 由基础 seed、文件 stem 和候选编号得到。

```bash
python -m src.inference \
  --original-checkpoint /mnt/d/ckpt/HoLa/Diffusion_svr_sq30_1500k.ckpt \
  --diffusion-weights '/mnt/d/hola_runs/diffusion_preference_continue/20261025T054547.727170Z/weights/steps/step=00005000.ckpt' \
  --input /path/to/00000178.png --seed 42 --num-samples 1 --output-dir /path/to/new_output
```

每个候选的解码数组写入 `network_pred/<id>_00/data.npz`，OCC 的 STEP 和诊断写入 `after_post/<id>_00/`。合法性以原生精度重读后的 solid 检查为准。

## 评估口径

```bash
python -m src.evaluate --pred-root /path/to/postprocessed_predictions \
  --gt-root /path/to/ground_truth --split-list /path/to/frozen_ids.txt --metrics condition,validity
```

此入口的 `validity` 沿用历史 HoLa 检查：读取 STEP，对 solid 设置 `tolerance=0.1` 后执行 BRepCheck。原生检查由 `src/eval/step_metrics.py:native_validity` 提供：mode 0 重读后直接检查 as-read solid。两种口径分别报告，当前口径选择仍在讨论。

默认汇总有历史限制：condition 的 `num_total` 使用 split 与已有目录的交集；validity 的 worker 异常可能被跳过。baseline 另记固定预定总数、目录数、STEP 数、失败／超时数，并列固定分母和已有目录分母的比例。不能仅凭单个汇总字段确定论文当年的统计协议。

## 预处理与维护

`python -m src.preprocess.extract_brep --help` 查看 STEP 提取接口；[datagen README](src/datagen/README.md) 描述场景制作、Blender 拍摄与修图。

审计与筛单工具显式传入数据、缓存和仓库外的报告目录：

```bash
python tools/audit_deepcad_v7_dataset.py --data-root "${RAW_DATA_ROOT:?}" \
  --condition-root "${CONDITION_DATA_ROOT:?}" --latent-root "${LATENT_CACHE_ROOT:?}" \
  --out-dir /path/to/research/topic/asset_audit --max-models 100
python tools/filter_deepcad_v7_lists.py --data-root "${RAW_DATA_ROOT:?}" \
  --condition-root "${CONDITION_DATA_ROOT:?}" --latent-root "${LATENT_CACHE_ROOT:?}" \
  --output-dir /path/to/derived_splits --report-dir /path/to/research/topic/list_filter \
  --no-require-real-photo --dry-run
```

## 结构与检查

```text
src/
  train.py  inference.py  evaluate.py
  common/        运行溯源、IO、OCC 公共工具
  preprocess/    原始 CAD 预处理、旋转、监督目标和固定 split
  datagen/       场景制作、Blender 拍摄与合成真实感图像
  datasets/      训练读取
  preference/    DPO 偏好数据生成与选择
  models/        vae/、diffusion/ 和共享算子
  postprocess/   拟合、裁剪、缝合与 STEP 构建
  eval/          指标、评估与报告
configs/  tests/  tools/
```

规则见 [AGENTS.md](AGENTS.md)，代码直接提交到 `main`。GitHub Actions 执行布局、禁止数据／子模块、可达性、import 分层、Ruff 和无 OCC/CUDA 依赖的维护测试。模型、OCC、真实小批量与 GPU 测试在已验收的本机／服务器环境执行并记录命令；本轮没有注册自托管 runner 或部署任务。

```bash
pre-commit run --all-files
python -m pytest tests/test_maintenance_tools.py
```

## 历史来源

原始方法与权重来源：[HoLa: B-Rep Generation using a Holistic Latent Representation](https://arxiv.org/abs/2504.14257)，ACM TOG / SIGGRAPH 2025。引用原始方法时保留论文名称和作者；Img2Brep 的研究改动以各次实现、checkpoint 和评估协议为准。
