# Project2 Phase 3 判别式精排改进与消融实施计划

以 17c3085 的 PLE + Dual-DIN 为基线，使用个人仓库 Lsland0808/OpenOneRec 的 feat/phase3-discriminative-ranking 分支。本地提交后 push，zgc-v100-2 的 /root/lixuanlin/project2/Phase3/OpenOneRec 只做 git pull --ff-only。数据和输出保留在仓库外。

## 实验顺序

| 阶段 | 实验顺序 | 要检验的问题 |
|---|---|---|
| A0–A4 | ID、三级 SID、BGE-M3 Caption、拼接投影、门控融合 | 纯 ID 基线的 Video 正样本 OOV 比例达 38.35%，语义能否改善长尾排序？ |
| B0–B4 | 上阶段入选配置、正向 DIN、正负 DIN、广告门控、联合 | 自然长播迁移能否改善广告冷启动？ |
| C0–C4 | DCN-V2、PLE、RankMixer、Top-1 MoE、域偏置 MoE | 排序质量与推理时间如何变化？ |
| Scaling | 64×2、128×2、128×4、256×4 | 固定 8 tokens、1 共享和 4 路由专家比较规模 |
| D0–D6 | BCE、Focal、BPR、Listwise、Focal+BPR、Focal+Listwise、独立温度 | 广告头部排序与采样概率校准 |
| E | 移除 SID、Caption、反馈、迁移、域偏置、联合损失、温度 | 在最终配置上做消融，等价配置复用，主基线、入选模型及有效消融复验 42、2025、2026 |

冻结原始词表，语义缓存按原 PID 关联。Video 主历史最近 100 条，正反馈取长播、点赞、关注、转发的并集，反感优先。训练按请求随机屏蔽一半反馈。Video 验证报告有反馈与无反馈两组，选模使用无反馈组，与测试一致。Ad 主历史和长播各 50 条，纯冷启动只在验证集上分析。

固定 Track A v2 全量 Top-50，按用户预留验证校准子集，剩余验证请求的双域平均 GAUC 决定晋级，严格提高才替换。温度仅拟合预留请求，分域单调变换不改变排序。Track B 沿用 label_pred 的 SID 反查规则。比较 Video GAUC 0.6683、NDCG@10 0.2770、Ad GAUC 0.8647、NDCG@10 0.4751 和 PLE P50 22.76ms，历史最佳来自不同配置。跨硬件或不同子集不直接归因。

## 训练与接续

每请求首个目标作正例，排除全部目标，采样 5 热门、7 均匀和 3 同域批内负例。AdamW，学习率 0.001，AMP，梯度裁剪 5，最多 15 轮，耐心 3。有效批量 256，显存不足则微批降至 128、64。每轮原子保存恢复点，按配置和种子复用结果。

在服务器仓库根目录运行 bash phase3/wait_and_run_phase3.sh，tmux 会话名 project2-phase3。每 300 秒读取 Project3 full-v2 状态，失败或异常退出则停止。完成后检查进程、锁及 GPU 1，连续两次无计算进程且空闲超过 30000 MiB 才启动。依次执行 GPU 冒烟、原模型回归、分片语义缓存、训练、评测和报告。中断后用相同命令恢复。查看 Phase3/logs/queue.log、.state 和 reports/phase3_failures.md。完成后检查 reports 下的 JSON、消融、规模、延迟、校准 CSV 和 Markdown 汇总。

## 部署与核验

- 服务器主解释器为 /root/venvs/phase4_4/bin/python。部署前在仓库根目录执行 `CUDA_VISIBLE_DEVICES="" /root/venvs/phase4_4/bin/python -B phase3/preflight.py`。本地执行 `python -B phase3/test_phase3.py`。
- BGE 原始权重为 bin。接续后单独调用 /root/venvs/qilin-rec/bin/python 的 PyTorch 2.9 在 CPU 上转换为 safetensors。若语义表超过显存的一半，Caption 留在主存并按批传入。延迟报告记录实际存放位置。
- 等待队列只绑定 GPU-cac038e1-7f07-7f58-675c-c86f4add96a3。用 `tmux new-session -d -s project2-phase3 'bash phase3/wait_and_run_phase3.sh'` 启动。前序状态为 failed 或任务消失且未完成时停止。第一次空闲检查成功后间隔 30 秒复核。
- 原权重用于分数回归。A0 按统一采样重新训练。原采样器多取热门负例再截断，新实现分别补齐配额，同域批内缺额由均匀采样补足。D 阶段 Focal γ=2，组内排序系数 0.3，MoE 均衡项系数 0.01。缩放实验单列。无效消融复用同一 checkpoint，不视为独立证据。
- 每个实验用代码提交、物品顺序指纹、配置和种子生成键。输出位于 outputs/<键>.json，训练目录为 checkpoints/<键>/。最终检查 .state/status.json、.state/COMPLETE 和 reports/phase3_results.json。可选实验异常时保留已完成结果并标记 FAILED。
