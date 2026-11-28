# Img2Brep：Claude Code 指南

`AGENTS.md` 是本仓库的权威指南，本文件只是 Claude Code 的入口。改动某个文件前，先读覆盖该文件的 `AGENTS.md`；两者冲突时以 `AGENTS.md` 为准。

## 必读

- 全仓库：`AGENTS.md`（研究目标、仓库与外部目录、代码卫生、路径对照与 checkpoint 迁移、数据契约、评估纪律）
- `src/`：`src/AGENTS.md`；预处理 `src/preprocess/AGENTS.md`；评估 `src/eval/AGENTS.md`；diffusion 内部 `src/models/SKILL.md`
- 研究记录在仓库外：`/mnt/d/hola_research/<主题>/`（`PLAN.md`、`README.md`／`NOTE.md`、`ARCHITECTURE.md`，ASCII 张量图，不用 Mermaid）。外部论文数字进对比表前先读 `/mnt/d/hola_research/baselines/README.md`。
- 黑板：`blackboard/note.md` 只放重要结论，`blackboard/mission/` 放待用户审阅、交 Codex 执行的实施方案（2026-11-28 起）。冲刺计划：`/mnt/d/hola_research/sprint_siggraph2027_20261128/PLAN.md`。

## 仓库形态（2026-10-30 整理后）

- 唯一分支 `main`，直接在 `main` 上提交；不开短期分支、PR 或 worktree（2026-11-26 起，用户决定：这是实验仓库，提交说明写清为什么、改了什么、怎么验证即可）。2026-11-28 已删 worktree `python_curve_eval`、`python_continuous_postprocess`（分支保留，tag `archive/pre-sprint-20261128/*`）和 codex 的游离 worktree；仍在的 `python_datagen_step1`、`python_room_generation` 是用户自己的数据生成工作，有进程在用，不要在其上开发，合并由用户决定。采纳的后处理是 `main` 里的 `recover_v4`。
- `blackboard/`（结论与方案）和 `paper/`（SIGGRAPH 2027 论文源码，`paper/README.md` 有模板要求与编译方法）是 2026-11-28 新建的顶层目录，还没进 `tools/check_repo.py` 的白名单，提交前先做 `blackboard/mission/0002`。
- 代码直接在 `src/` 下：`train.py`、`inference.py`、`evaluate.py`，以及 `common/ preprocess/ datagen/ datasets/ preference/ models/{vae,diffusion}/ postprocess/ eval/`。旧 `src/brepnet/...` 路径的对照表在 `AGENTS.md`。
- 运行目录默认 `${IMG2BREP_RUNS_ROOT:-/mnt/d/hola_runs}/<exp_name>/<UTC 时间戳>/`；整理前的 checkpoint 先用 `tools/migrate_checkpoint.py` 迁移再 resume。
- 当前状态（2026-11-28）：VAE 已于 2026-11-26 回到发布版 HoLa 重做，先量再改（噪声底、换成正确答案的上限表）；DeepCAD 第一轮 12 个 run 的结论见 `/mnt/d/hola_research/hola_frozen_encoder_control_20261126/ROUND1_LESSONS.md`。ABC 用 v8 清单（`src/preprocess/splits/abc_v8_*_7_100.txt`），发布 ABC 权重在 v8 validation 原生合法 81.6%，四桶 86.0 / 62.9 / 45.8 / 30.9%（`/mnt/d/hola_research/abc_baseline_20261126/REPORT.md`）；同协议下 HiFi-BRep 63.0%（`abc_competitor_vae_20261127/REPORT.md`）。ABC v8 底座模型（B 组，配置 a1937e4d，发布配方、118 万步）2026-11-28 起在 142 训练。更早的 shared curve + UV 一线（best42471，90.99%）已被取代。Diffusion 侧仍使用原版 HoLa AE 与 32 维 latent cache；换 VAE 需要重编码 cache 并重训 diffusion。

## 常用命令

```bash
python -m src.train --config-name <config> [Hydra overrides]
python -m src.evaluate --help
python -m pytest tests/test_<topic>.py          # 只跑相关测试
pre-commit run --all-files                       # 布局、死模块、import 分层、ruff
python tools/migrate_checkpoint.py OLD.ckpt NEW.ckpt --dry-run
```

## 评估口径（VAE / 端到端）

- 当前保留两种合法性口径：mode 0 重读后直接检查 as-read solid，以及历史 tolerance=0.1 后的 BRepCheck。baseline 的比较协议和最终主口径待讨论，分别报告两种口径及固定／已有目录分母，不用 success marker 替代合法性。
- 固定 DeepCAD validation 3495 件（`src/preprocess/splits/deepcad_v7_contract_validation.txt`；原清单 3505 件），两种分母都报告；失败和超时留在分母里。用 validation 调规则，test 只在方案冻结后评估一次。
- raw 面/边 CD²、face-pair P/R/F1，以及 STEP 几何的“共同可测集合”分开报告。不能把 raw 几何的改善直接当作合法率的改善。

## 协作

- 讨论和笔记默认用中文，代码标识符用英文。区分源码事实、运行结果、文献结论、用户观察和研究假设。
- 模型代码直接呈现计算，不要逐层写 shape/dtype 校验或 `validate_*` 包装（见 `AGENTS.md` 的 2026-10-18 约定）。
- 检查即规范：pre-commit 失败时修代码，不跳过 hook。一次性脚本与记录写到 `/mnt/d/hola_research`，不进代码仓库。
- 分工（2026-11-28 起，用户决定）：Claude 只分析结果、讨论方案，只写 Markdown，只运行已有脚本和命令；要实现的东西写成 `blackboard/mission/` 里的方案，用户审阅后交 Codex。对齐发布配方必须读归档的训练代码（`archive/2026-10-16/*` tag 下的 `src/brepnet/train.py`），不能只看 checkpoint 的 hyper_parameters。
- 保留未提交的工作；不要 force push 或 reset；不要提交数据、权重和凭证。提交后核对 `.git/hola-sync/status.json` 再报告 5090 同步结果。
