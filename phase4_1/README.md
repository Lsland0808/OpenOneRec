# Phase 4-1 域感知结构化打分实施计划

在 zgc-v100-3 上等待 TIGER 完成，冻结 OneRec-1.7B-Pro 和 Phase 2-2 best_lora，使用 Phase 0 Track A v2。分支为 feat/phase4-1-domain-aware-scoring，基于 f34c13d。

## 验证和选型

- Video 7753 条，Ad 5978 条，每请求 50 个候选。P0 沿用原生提示，P1 添加域标记，P2 结构化历史，P3 仅广告移除长播。P4/P5 仅在 Video 验证集比较正反馈和额外负反馈，使用相同 430 条主历史预算、正负各 20 条，负反馈优先。测试不使用反馈标签。
- S0 五 Token 原始似然，S1 减去 α 倍训练 SID 对数先验，S2 按请求的唯一 SID 前缀逐层归一化，S3 对 S2 去偏。先验对每域训练目标按出现次数加一平滑，空间大小 8192³。α 在 0、0.1、0.2、0.3、0.5、0.7、1 中搜索。P4/P5 只跑 S0。
- 每域依次保留距最高 GAUC、NDCG@10 不超过 0.0005 的组，再选平均耗时最低者。保存 selected_config.json 后才评测 Video 38781、Ad 27677 条。每域 2000 次按 UID 配对抽样。OOV 按 idx2pid 去掉前两项重算。热门度按训练频次 0、1 至 5、6 及以上分组。
- P0 复用旧分数，每域验证回放 128 条，要求最大绝对偏差低于 0.2、Top1 一致率至少 97%，另比对独立前向。联合计时包含 Prompt、Shared KV、Trie，不代表单项独立延迟。复用旧缓存时报告原基线延迟。

## 运行与恢复

在 /root/lixuanlin/project2/Phase4-1/OpenOneRec 中执行
`tmux new-session -d -s project2-phase4-1 'bash phase4_1/wait_tiger_then_run.sh'`。
脚本持有独立队列锁，等待 TIGER 锁释放并核实状态、三组结果及汇总。异常即停，GPU 有其他进程时每 300 秒重查。每 200 请求原子保存分块，同一版本重启复用完整块。使用 FP16 SDPA，候选分块按 10、5、2、1 退避。

核查上级目录 status.json 和 logs/master.log。完成后将 outputs/phase4_1_summary.md 和统计结果纳入项目过程记录，保留负结果。无 Phase 4-2 接续。
