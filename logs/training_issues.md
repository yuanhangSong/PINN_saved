# 训练问题日志

## 2025-01-26 方案2后续问题

### 问题现象
- 训练一直在回滚 (RepeatEpoch = 1)
- Loss没有下降趋势 (在3.4-3.6之间波动)
- Alpha保持在5.0000e-01不变

### 分析
方案2虽然解决了IndexError，但可能导致新问题：
1. **频繁回滚**: 每次都触发diff_ratio >= 1.2条件
2. **学习停滞**: loss无法有效下降
3. **Alpha固定**: 没有正常的alpha调整机制

### 可能原因
1. 去掉speed平滑后，训练确实变得不稳定
2. 回滚机制过于敏感
3. 需要调整diff_ratio阈值或其他参数

### 根本原因分析
**问题定位**: 
- `prev_diff = 1.0` (初始值)
- 去掉speed平滑后，`current_diff` 总是 > 1.0
- 导致 `diff_ratio = current_diff/prev_diff >= 1.2` 一直成立
- 每次都触发回滚，无法正常训练

### 解决方案

**方案A: 调整回滚阈值** (推荐)
```python
if (diff_ratio < 2.0 and diff_ratio > 0):  # 从1.2改为2.0
```

**方案B: 温和的speed平滑**
```python
speed = 0.9*speed + 0.1  # 轻微平滑，不影响学习速度
```

**方案C: 动态阈值**
```python
threshold = 1.2 if epoch > 10 else 3.0  # 前期宽松，后期严格
```

### 实施记录
**2025-01-26 15:30** - 实施方案A
- 修改文件: `models/model_res_sigmoid_multi.py` 第1126行
- 将回滚阈值从 `1.2` 调整为 `2.0`
- 预期效果: 减少频繁回滚，允许训练正常进行
- 状态: ✅ 已完成，等待测试结果

**2025-01-26 16:00** - 恢复speed平滑机制
- 修改文件: `models/model_res_sigmoid_multi.py` 第1076行
- 取消注释 `speed=alpha*speed+1-alpha`
- 原因: 调整回滚阈值后训练效果仍不佳，决定恢复原始的speed平滑机制
- 预期效果: 恢复训练稳定性，避免因速度变化过大导致的训练不稳定
- 状态: ✅ 已实施