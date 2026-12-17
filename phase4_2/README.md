# Phase 4-2 分域 LoRA

从 Phase 4-1 a14dc14 派生。modeling_domain_lora.py 源自本仓库 3ad1c80 的 phase4_4。复用 Phase 2-2 原始数据集、训练模板、优化参数及快速验证。新增可选验证域和路由回调，默认仍为双域。训练前冻结 OneRec-1.7B-Pro，单域 PEFT rank 32，联合模型共享与分域各 rank 16，含标量门控。A3 按域加载 A1 或 A2。A4 在每次参数更新内分别执行两域前反向。最后一批保留余数。

在服务器仓库根目录使用 /root/venvs/phase2_2/bin/python。先运行 CUDA_VISIBLE_DEVICES="" python -B phase4_2/preflight.py，再用 tmux 启动 bash phase4_2/wait_phase41_then_run.sh。该脚本锁住本任务并等待 4-1 锁释放，校验状态、版本、回放和结果后等待 GPU。失败时查看 Phase4-2 下的 status.json 和 logs/master.log。相同提交可重启同一脚本，按每 100 步及验证点断点恢复，评测按每 200 条请求复用分块。切换版本前归档旧训练目录。

A0 原生分数复用 Phase 2-2，选定打分复用 4-1 已校验的配置和分块。每域 128 条原生回放是本轮 GPU 检查，完整回放读取 4-1 验收结果。验证和测试均采用冻结 Track A v2，结果按同域同打分对比，报告用户聚类 2000 次 bootstrap、切片和效率。A1/A2 评测包含在 A3。输出在 outputs/phase4_2_results.json 与 phase4_2_summary.md。无 Phase 4-3 自动接续。
