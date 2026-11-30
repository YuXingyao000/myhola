# 源码指南（src/）

研究目标、协作原则、代码卫生与路径对照见根目录 [AGENTS.md](../AGENTS.md)。本文件描述当前实现与接口约束；允许有理由的架构重设计，不把已有实验方向设为固定路线。

## 入口与配置

- `train.py`：`python -m src.train`，`UnifiedTrainer` 根据 `model.stage` 分派 VAE / diffusion，数据类通过 `dataset.name` 查找。
- 多卡由 `trainer.devices` 启用，W&B 仅记录；`batch_size`／`num_workers` 按卡计。joint-boundary frozen 默认 8 卡 × batch 32，joint 每卡 batch 4；改变全局 batch 后要重新核对样本曝光预算。正式测试／NPZ 导出暂要求 `trainer.devices=1`，避免 distributed sampler 补齐产生重复输出。变长 packed geometry 配置关闭 `trainer.cudnn_benchmark`，其他配置保留原行为。
- 所有训练入口默认使用 `${IMG2BREP_RUNS_ROOT:-/mnt/d/hola_runs}/<exp_name>/<UTC 时间戳>`。`trainer.run_dir` 指定完整路径；续训／测试显式提供 `trainer.resume_from_checkpoint`，恢复原 run。`trainer.output_dir` 始终表示输出根，不被 Hydra 改写成 run。运行目录和逐对象 NPZ 合同分别由 `common/run_management.py`、`common/prediction_export.py` 管理。
- `models/__init__.py`：`build_model`；主模型在 `models/vae/` 与 `models/diffusion/preference.py`。旧 `models/diffusion*.py` 兼容导出已删除。
- `inference.py` 读取图片、发布版 SVR 和 DPO 权重，输出去噪、VAE 解码后的几何与 `recover_v1` STEP。

- `evaluate.py`：`python -m src.evaluate`；`postprocess/` 完成解码后预测整理与 OCC B-Rep 构造，阶段、索引及周期修复约定见 [postprocess/AGENTS.md](postprocess/AGENTS.md)。
- 行为配置归属 `configs/model/`、`dataset/`、`condition/`、`trainer/`、`datagen/`（偏好对生成）；不要复活已移除的 `model.py`、`diffusion_model.py`、`train_diffusion.py` 入口。

## VAE：表示与解码

`train_vae_hola_owner` 从原 HoLa light 权重全量训练。原 Intersection 的有向输出同时接唯一的 classifier 和原版 edge feature loss。新增模块只给几何解码提供同属一个面的边界消息，最终拼接读出初始为 [I,0]。Teacher、粗曲线与最终有向半边共用原 CNN/bbox。训练用原 sampled BCE、原重建和 KL，不使用角点或端点损失。新跑用 `model.init_hola_checkpoint`，完整模型加载用 `model.checkpoint`，续训用 trainer 的 resume。实验与逐点对齐结果见 `/mnt/d/hola_research/hola_owner_exchange_20261118/`。

保留的大 owner 入口为 `train_vae_hola_owner_wide`：width/geometry_dim 均为1024，其他结构和8卡×每卡8×累积2、lr=2e-5、10000步预算沿用小 owner。所有候选先参与交流，之后才选取监督／输出行；不要用已归档的 selected-owner 或 geometry-classifier 实验覆盖同名类。2026-11-26 的 PR/worktree 整理记录与归档索引见 `/mnt/d/hola_research/pr_worktree_audit_20261126/`。

2026-10-18起使用 `models/vae/` 包，具体结构见 [说明](/mnt/d/hola_research/vae_structure/README.md)。`BaseVAE`约定编码、采样、解码与forward接口，但允许各版本不同的参数和返回结构；主类在legacy/intersection/joint三个文件。组件在encoders/decoders、监督在losses、权重迁移在checkpoints、投影在geometry。旧模块导入仍兼容，旧日期记录中的 `vae.py`／`blocks.py` 为历史位置，不据此继续往旧文件堆代码。

模型按根指南的“实验代码与架构记录”约定编写：不在各层重复 shape/type/device/finite 检查，不另建 validator 隐藏这些检查。`forward` 用简短形状注释展示真实计算；实际 mask、空候选、精度转换照常保留。实验整体的层级结构、张量职责、配置和实现 hash 放在主题 `ARCHITECTURE.md` 的 ASCII 图中，与代码执行解耦。当前 UV 实验见 [架构快照](/mnt/d/hola_research/uv_boundary/ARCHITECTURE.md)。

`models/vae/legacy.py` 的 `AutoEncoder` / `AutoEncoder_light` 编码面 UV 采样点、半边采样点与 edge-face connectivity；图网络、注意力与全局聚合把几何／拓扑融合到每面 latent。常用 latent 维度是 `8 × 2 × 2 = 32`。这是包含全局信息的 holistic 表示，不能直接当作独立局部 surface code。

`sample()` 内部参数化 mean/logvar，但返回的缓存统计量是拼接的 **mean/std**。解码器恢复面几何，并通过有序 face pair 的 neural intersection 预测连接和有向半边几何。每个 pair 只产生一个候选半边；多重公共边、复杂裁剪和全局闭合不能由 adjacency 分类保证。最终合法 solid 仍依赖 `postprocess/` 的拟合、优化、裁剪与缝合。

改变 VAE 或归一化时说明旧 latent cache、AE checkpoint 与 diffusion checkpoint 是否兼容；不能复用名称相同但定义不同的缓存。正式 diffusion run 确认冻结 AE 加载了正确 checkpoint，并与 cache 同源。

`vae/joint.py:AutoEncoder_joint` 是独立的 shared-boundary decoder 变体，解码 block 在 `vae/decoders/joint.py:JointBoundaryDecoder`，匹配与损失在 `vae/losses/joint.py:joint_boundary_loss`。训练合同在 [PLAN](/mnt/d/hola_research/joint_boundary/PLAN.md)。使用 `AutoEncoder_joint_dataset`，encoder 保持旧 face／half-edge 输入；shared-boundary target 只用于匹配与监督，不作为 decoder 输入。`freeze_encoder` 由模型同时控制梯度与 train/eval 模式；trainer 的 `trainable_scope` 保持 `all`。

`AutoEncoder_intersection` 是原 light VAE 的一轮反馈变体，协议与命令见 [README](/mnt/d/hola_research/intersection_refinement/README.md)。使用相同严格 dataset/accepted split 校验互反半边，输出仍为 `legacy_half_edges`。`vae/encoders.py:HolisticEncoder/FacePosterior` 保留原 encoder/posterior，`vae/decoders/intersection.py:IntersectionDecoder` 枚举全部对象内有向非 self 面对，`vae/decoders/refinement.py:IntersectionRefiner` 从预测几何与预测概率生成 ΔF/ΔE，原几何头与线性 classifier 复用。只对 logits 双向平均。GT 不筛 decoder 候选；`vae/losses/intersection.py:IntersectionLoss` 集中处理原目标、global XYZ、连续网格贴合与 GT 对应 twin 一致性；投影计算与 tensor 状态结构分别位于 `vae/geometry.py` 和 `vae/state.py`。`model.init_legacy_checkpoint` 严格迁移整个旧模型；`model.checkpoint` 严格加载完整模型；resume 跳过所有组件初始化。默认冻结 encoder/posterior；latent cache 兼容还要求实际 encoder checkpoint、输入与 posterior 同源。没有额外 decode face 去重，也没有显式 loop/vertex 预测。保留原 `inter`/classifier，独立拓扑 head 不属于本轮范围。

2026-11-09 Decoder面特征扩宽实验：`model.decoder_face_dim` 默认null（沿用latent宽度），入口`train_vae_decoder_face128`设128。仅Decoder的面特征接口改变，latent仍32、edge仍64；面CNN输入为32×2×2，Intersection输入128、输出64，Refiner面增量128。三套边几何头、loss及FP32配置沿用roles_best7885，全模型训练。先用`tools/migrate_checkpoint.py --decoder-face-dim 128`生成新初始化文件，不能resume旧32维工作特征的optimizer；全量训练后旧latent cache与diffusion不默认兼容。方案与是否训练/有效的状态以`/mnt/d/hola_research/decoder_face_width/`及实际run为准。未证明收益前保留null对照；固定validation比较后删除失败配置或固定胜出宽度。

`train_vae_intersection_local` 是可选的局部注意力 inter 实验，见 [协议](/mnt/d/hola_research/intersection_local/README.md)。`model.intersection.kind=local_attention` 用面 pair 的单 Query 读取两面 CNN 局部特征与预测 XYZ；保留有向 E、classifier、refiner 和原损失，不引入 H/P。local 分支的 `model.init_refinement_checkpoint` 仅替换旧 `decoder.inter.*`，严格保留全部其他权重，创建新 run／optimizer；完整 local checkpoint 仍严格加载／resume。新分支的 candidate 分块独立于 refiner 分块，不能混用。旧配置默认 legacy，不改变旧 checkpoint 架构。

2026-10-12 local容量修正后，主配置使用 `block_type=transformer_decoder`，恢复原inter的8层512维／8heads／FFN2048／dropout0.1和完整self-attention＋cross-attention＋FFN，输出写 `intersection_local/full_capacity`。此前2层128维版本仅作为历史证据保留；复现／续训用 `train_vae_intersection_local_small_legacy`。缺省block_type按历史cross_attention解释，防止旧checkpoint语义漂移。两种架构不能混用权重；不得仅凭遗留顶层 `intersection_layers: 8` 推断历史local实际容量。

2026-10-13 将 `holistic_encoder.py`、`local_intersection.py`、六个 `intersection_*` 与三个 `joint_*` 文件归并至 `vae.py`／`blocks.py` 后移除原文件。原模型注册名称、模块属性和已有 state key 保持不变；移动类的源码位置不改变旧 checkpoint 的层级。local 网络 block 为 `blocks.py:LocalPairIntersection`，模型注册仍统一指向 `vae.py`，不新增 trainer 分支。

可选最终边几何头调制见 [curve_conditioning README](/mnt/d/hola_research/intersection_refinement/curve_conditioning/README.md)。`model.curve_conditioning` 默认 `{enabled: false, hidden_dim: 128}`；仅支持 `intersection.kind=legacy` 且 refinement 开启。`blocks.py:FacePairConditioning` 从 `[E1,F1_i,F1_j]` 产生缩放／偏移，仅施加于 refined edge CNN 和 center/scale MLP 的最终输出层之前，coarse 与 encoder-edge teacher 路径不调制。末层零初始化；原 inter 的层数、宽度与原损失不变。此分支的 `model.init_refinement_checkpoint` 严格保留原 refinement 全部旧参数，只允许新增 `decoder.edge_geometry.conditioning.*`，拒绝缺少旧参数、额外参数、形状不符及已 conditioned/local 来源。完整 conditioned checkpoint 使用同配置的 `model.checkpoint` 或 resume 严格加载；这不是 local 分支的 inter 替换迁移。

对 `AutoEncoder_joint`，旧 encoder 权重只能通过 `model.init_encoder_checkpoint` 做显式组件迁移；完整新模型权重初始化使用 `model.checkpoint` 严格加载；恢复优化器／步数使用 `trainer.resume_from_checkpoint`。新模型禁止旧 trainer permissive `init_from_checkpoint`；resume 时不重复迁移旧 encoder，也不能在无权重来源时冻结随机 encoder。新 VAE `v_test=True` 返回 `{"items": list[dict]}`，每个对象保留本地实体编号与表示标签；旧 VAE 测试保持 batch=1，不能把整个 batch 重复写入各样本。

`train_vae_intersection_point_feedback` 在已训练 conditioning 上新增最终曲线逐点反馈，见 [协议](/mnt/d/hola_research/intersection_refinement/point_feedback/PLAN.md)。`blocks.py:CurvePointFeedback` 用每点17维预测几何观察加E/两个owner F，145→128→64→3末层零初始化，新增27139参数。所有几何读取与新增MLP/坐标加法使用FP32，原主干仍遵循既有AMP。无点序号/空间池化/GT筛选；方向分量、bbox、face输出不直接修改；local XYZ和global XYZ同时修正。`init_curve_feedback_checkpoint` 仅允许从完整已conditioned、无feedback的legacy/refinement来源新增这6个tensor，full/resume保持严格加载；通用trainer的resume清除此初始化来源。`trainer.max_time` 默认null，本轮配置8小时；Timer时间计入checkpoint，续训须设置足够的累计预算。

2026-10-15 新增可选 [Encoder边内容消息实验](/mnt/d/hola_research/encoder_edge_value/PLAN.md)。`blocks.py:EdgeValueGATv2Conv` 保留原GATv2 attention/value/self-loop/bias，增加原始 `[target F,source F,E]` 的 `128→64→32` 消息增量，末层零初始化。`vae.py:HolisticEncoder` 按 `model.encoder_edge_value.enabled` 替换五层GAT，旧key不变，仅新增51,680参数，默认关闭。`init_encoder_edge_value_checkpoint` 只从完整conditioned、无point-feedback/value分支的模型迁移；完整加载/resume仍严格匹配。`train_vae_encoder_edge_value` 两组均解冻encoder/posterior/decoder，恢复既有KL项；原GAT解冻对照与候选使用相同预算。此实验改变latent语义，旧cache/diffusion不可直接认定兼容。

2026-10-17 新增可选 [UV面编码器](/mnt/d/hola_research/uv_face_encoder/README.md)。`blocks.py:UVFaceEncoder` 接收`[M,6,16,16]`，几何MLP与归一化UV索引MLP相加，六层512维／8heads／FFN2048的PreNorm attention保留全部256 tokens，单query汇聚后输出`[M,32]`，再进入原面间attention／GAT／global／posterior。`model.face_encoder.kind`默认`cnn`，`uv_attention`只替换`encoder.face_coords`；旧默认参数、state与RNG行为不变。新模块22,219,040参数，比旧CNN增加171,000；不增加最终latent维度。`init_face_encoder_checkpoint`严格验证完整conditioned来源（包括被弃用的旧CNN），仅初始化UV、保留其余689项；新run解冻全模型，旧loss及KL不变。完整UV加载须同配置并清空组件初始化，resume自动清空；strict state加载不替代对nhead等无shape变化配置的核对。入口`train_vae_uv_encoder`，不混用local-inter、point-feedback或edge-value。仅实现与CPU合同验证已完成，未正式训练、未验证OCC收益；旧cache／diffusion不能默认兼容。

2026-10-19 新增可选共享曲线/逐侧UV实验，见 [架构快照](/mnt/d/hola_research/shared_curve_uv/ARCHITECTURE.md)。`train_vae_shared_curve_uv` 保留CNN encoder冻结、原8层512维inter及refiner；只在final用`SharedCurveFusion`将互反h融合为共享g，经原曲线头解码一次，再反序展开为两条半边。`CurveConditionedUVPathHead`读取实际预测XYZ、g、该侧h和owner F；数据/sidecar不变，loss内部采用同一GT参数化。`init_shared_curve_checkpoint`从已训练UV-boundary来源显式迁移，新增45,630参数。实现/两机小批量验证完成，正式训练及合法率收益未验证；任意face重排的严格等变性与曲面UV回代相等不作保证。新结构默认关闭。

2026-10-20 新增 [latent容量扩展](/mnt/d/hola_research/latent_expansion/README.md)；
`train_vae_latent_expansion` 将 `latent_channels` 8→16，面/latent32→64、边64→128，
原CNN与attention主干的层数/隐藏宽度不变。`init_latent_expansion_checkpoint`
在已有checkpoint模块按语义段扩展完整同结构权重；新run解冻全部VAE，不能resume旧32维。
mean初始化近等价，随机重参数采样分布不等价。sum KL系数5e-7，32维解冻对照1e-6，
其余loss权重相同；对照入口 `train_vae_latent_expansion_control`。
旧32维latent缓存和diffusion不兼容，后续评估必须各自Encoder编码。完整层级与验证边界见
[ASCII架构](/mnt/d/hola_research/latent_expansion/ARCHITECTURE.md)，未训练的实现不算有效性证据。

2026-11-12 可选Final角点监督：`train_vae_vertex_groups`沿用curve-head-roles结构，仅将`loss_weights.corner_weight`从默认0设为1；`dataset.vertex_group_root`读取离线原生STEP顶点标签。`losses/corner.py`对同一native顶点、不同canonical曲线的首末XYZ计算L1，按端点对→角点→对象→batch平均（无角点对象贡献0）。`corner_gap`是同口径欧氏距离诊断。单闭合边自身首尾不进入跨边项；不新增Teacher/Coarse损失，Final的正常上游梯度仍保留。该项没有模型参数，旧checkpoint可严格加载；32/128 Decoder面宽均支持，选择128权重时需显式配置宽度。未启动正式训练或证明收益。固定validation端点误差与相同后处理下valid rate确定去留后，删除失败项或固定有效配置。完整记录见`/mnt/d/hola_research/vertex_group_supervision/ARCHITECTURE.md`。

2026-11-26 Encoder pcurve输入实验：`train_vae_pcurve_input` / `AutoEncoder_pcurve_input`只在原light Encoder的GAT后增加原生UV曲线输入。每条16点pcurve编码512维；每面query读取自身多条curve KV，4层cross-attention（8heads、FFN2048），零初始化512→32残差加回；原global/posterior/Decoder/teacher及9项loss不变。`PcurveInputDataset`保留legacy几何/负例，native_pcurve_v4只提供UV/owner（含seam），检查源NPZ hash，不替换三维边GT。新增21,066,784参数，全量训练；`init_hola_checkpoint`严格加载发布权重，完整checkpoint/resume严格加载且不重开旧来源。配置对齐发布版AdamW/lr1e-4/wd.01/FP32/8×48；新trainer optimizer默认仍Adam/wd0。完整结构、数据与实际训练状态见 `/mnt/d/hola_research/encoder_pcurve_input_20261126/ARCHITECTURE.md` 和 README；不据预检宣称研究收益。

## 灰模 SVR 与 DPO

1. `datasets/preference.py` 读取 rotation 0 的 GT posterior mean，随机复制并打乱到 30 个面 slot。偏好对取同图生成的两个原始 30×32 latent。训练和推理都读取同一视图的 RGB，并缩放到 224×224。
2. `models/diffusion/denoiser.py` 定义全局 CLS 条件的去噪网络。冻结 DINOv2 的 1024 维 CLS 投影为 256 维，与每个 slot 的 768 维 noisy face 特征拼接。加时间嵌入后，24 层 pre-LN Transformer（1024 宽、16 头、FFN 2048）预测每个 slot 的 32 维噪声。
3. `models/diffusion/preference.py` 组装 GT epsilon MSE 和偏好损失，公式在 `losses.py`。winner/loser 共用时间步和噪声，训练仅更新 policy。第二轮从第一轮 step 5,000 初始化 policy，继续使用发布 reference 和新的 Adam。
4. `models/diffusion/legacy.py` 严格加载发布权重和 DPO 权重，逐图采样 1,000 步，去重并用发布 VAE 解码；推理只需图像、权重和 seed。每图一次和 `recover_v1` 对应历史 3,505 件 validation 的比较协议。

训练时的真实面数用于 GT 打包。面顺序没有固定语义，任何面级标签或邻接都应使用相同的 slot 映射。换 VAE 后须核对 cache、decoder 和 diffusion 的表示兼容性。

## 修改与验证

`AutoEncoder_dataset3` 支持规范字段 `raw_data_root`、`epoch_scale_factor`、`condition_name`、`condition_data_root` 及旧别名，双定义冲突报错。

重设计交代训练／推理各自可得的信息、face correspondence、mask、相机约定、输出表示、checkpoint 迁移及最终评估。联合 geometry/topology 训练可以作为新方向，需明确损失语义和权重，不沿用旧指南中限制联合训练的默认立场。

相关检查包括导入、配置消费、真实小批量前向／反向、有限梯度、排列一致性与训练／推理接口。只运行与改动有关的测试；研究有效性由固定协议的下游结果判断。文档整理不需要启动训练或下载模型。
