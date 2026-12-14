MIT · [NonameUntitled/tiger](https://github.com/NonameUntitled/tiger/tree/8ec51b32f985025d77fe4ecd2294525c0524db1d) · 见 upstream/tiger/LICENCE。上游为第三方复现。

Beauty 调用上游 train_tiger.main，保留原始数据、配置、模型、AdamW、采样、Beam-100 过滤器和指标回调。继承 Trainer 增加按 epoch 恢复和结果导出。上游过滤器的多用户前缀广播与按用户独立过滤存在差异，Beauty 保留上游行为。

RecIF 继承 TigerModel，直接调用其 T5 和初始化逻辑，三层 8192 SID、用户哈希 2000 桶，末尾保留工具 token。允许历史重复。完整生成空间来自原始 PID→SID 表，重复 PID 取最后一行。反向映射使用官方 sid2pid.json 和降采样后最大频次策略，缺失按官方返回 0 并统计比例。SID 真值来自原始 metadata.answer。

RecIF 按全前缀索引均匀有放回抽样，每步由 seed 42 和 step 确定。单域历史最多 19 项，目标列表逐条展开。Mixed 每步各域 128 条，历史前缀不拼接无法对齐时间的长播。标签预测使用原始 hist_longview 和候选三层 SID。FP32 训练，单域 50k、混合 80k 步上限，连续五次验证无提升即停止。
