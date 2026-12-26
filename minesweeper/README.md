# 扫雷神经网络实验

项目使用 9×9 棋盘和 10 颗雷。当前模型将每格的 10 种可见状态编码为 810 个输入，经一个 256 单元的隐藏层输出 81 个踩雷分数。

- [打开训练回放](visualizations/training_trace.html)可查看每步的正向传播、反向传播、参数更新和棋盘预测。
- [CNN 学习笔记](CNN学习笔记：卷积、感受野与梯度手算.html)可离线查看卷积、感受野和梯度手算。
- 本地的 507 万步最佳存档 `checkpoints/minesweeper_low_rate_7370k_best.npz` 在两组固定棋盘上分别赢了 784 和 789 局，合计胜率 78.65%。
- [最近一次续训评估](results/minesweeper_low_rate_8070k_results.json)记录了从 507 万到 807 万步的 30 次评估，配套的[胜率曲线](visualizations/minesweeper_low_rate_8070k_win_rates.png)显示了两组胜率相对起点的变化。

## 运行

从仓库根目录用已有的 `.venv` 运行。教学演示使用 NumPy，长期训练和逻辑测试还需要 PyTorch。

```sh
cd minesweeper
../.venv/bin/python minesweeper.py
../.venv/bin/python -m unittest -v test_minesweeper_logic
../.venv/bin/python minesweeper_continue_low_rate.py --help
```

第一条 Python 命令运行 100 步教学训练并用刚训练的模型玩一局，同时重新生成损失图和训练回放。续训脚本的 `--start` 和 `--end` 使用累计步数，`--source` 指向起点存档，`--prefix` 决定输出文件名前缀。用不同实验名可以从同一存档开启新的续训。

## Python 文件

| 文件 | 用途 |
|---|---|
| [`minesweeper.py`](minesweeper.py) | 棋盘生成和编码、NumPy 正向及反向传播、Adam、单局演示、回放和损失图生成。 |
| [`minesweeper_experiment.py`](minesweeper_experiment.py) | 长训练、失败对局回放、PyTorch 实现、固定棋盘评估和存档读写。也提供根据可见数字推断确定安全格与雷位的函数。 |
| [`minesweeper_logic_training.py`](minesweeper_logic_training.py) | 用确定安全格、确定雷位和角落局面补充监督，测量专项选格表现。 |
| [`minesweeper_priority_training.py`](minesweeper_priority_training.py) | 自玩并保留失败轨迹，额外采样「已有确定安全格却踩雷」的局面。 |
| [`minesweeper_compare_rates.py`](minesweeper_compare_rates.py) | 对照 `0.0001` 和 `0.00005` 两种学习率，复测第二组固定棋盘。 |
| [`minesweeper_continue_low_rate.py`](minesweeper_continue_low_rate.py) | 从指定存档继续训练，按配置间隔在两组固定棋盘上分别复测。 |
| [`compare_depth.py`](compare_depth.py) | 历史单步实验，比较不同宽度和深度的全连接网络。 |
| [`analyze_features.py`](analyze_features.py) | 历史单步实验，分析模型对数字线索和已翻开格形状的依赖。 |
| [`test_minesweeper_logic.py`](test_minesweeper_logic.py) | 检查确定安全格和雷位的推导、角落局面与专项损失的梯度。 |

两个历史单步实验使用早期的 PyTorch 批次接口。当前 `make_batch()` 返回 NumPy 数组，直接运行会在张量操作处报错。

## 模型存档和评估记录

`checkpoints/` 的 `*_checkpoint.npz` 保存最近一次落盘状态，`*_best.npz` 保存符合当轮筛选规则的最佳模型。完整存档包含模型权重、Adam 状态、随机数状态和失败回放，有专项回放的实验还保存专项样本。早期的 `minesweeper_experiment_best.npz` 只包含权重和评估摘要。其余大型存档由 Git 忽略，保存在本地。

`results/` 的 JSON 记录每次评估的步数、胜场、胜率和训练设置。双组实验的 `wins` 对应第一组，`second.wins` 对应第二组，`combined_wins` 是两组合计胜场。部分历史记录的来源字段保留了整理前的绝对路径，可按文件名在 `checkpoints/` 查找。

| 评估记录 | 实验 |
|---|---|
| [`minesweeper_experiment_results.json`](results/minesweeper_experiment_results.json) | 早期训练和失败回放基线。 |
| [`minesweeper_finetune_results.json`](results/minesweeper_finetune_results.json) | 从 120 万步存档降低学习率续训。 |
| [`minesweeper_finetune_lr0.00025_results.json`](results/minesweeper_finetune_lr0.00025_results.json) | 以 `0.00025` 续训至 200 万步。 |
| [`minesweeper_logic_results.json`](results/minesweeper_logic_results.json) | 加入确定安全格和雷位的专项监督。 |
| [`minesweeper_logic_balanced_results.json`](results/minesweeper_logic_balanced_results.json) | 降低专项损失权重，只与真实雷位比较排序。 |
| [`minesweeper_logic_guided_results.json`](results/minesweeper_logic_guided_results.json) | 加入有额外线索的角落局面。 |
| [`minesweeper_priority_results.json`](results/minesweeper_priority_results.json) | 提高「有确定安全格却踩雷」局面的回放频率。 |
| [`minesweeper_lr_comparison_results.json`](results/minesweeper_lr_comparison_results.json) | 两个学习率的 30 万步对照及第二组棋盘复测。 |
| [`minesweeper_low_rate_2670k_results.json`](results/minesweeper_low_rate_2670k_results.json) | 237 万至 267 万步的双组评估。 |
| [`minesweeper_low_rate_5570k_results.json`](results/minesweeper_low_rate_5570k_results.json) | 257 万至 557 万步的双组评估。 |
| [`minesweeper_low_rate_7370k_results.json`](results/minesweeper_low_rate_7370k_results.json) | 437 万至 737 万步的双组评估。 |
| [`minesweeper_low_rate_8070k_results.json`](results/minesweeper_low_rate_8070k_results.json) | 507 万至 807 万步的双组评估。 |

## 可视化文件

| 文件 | 用途 |
|---|---|
| [`training_trace.html`](visualizations/training_trace.html) | 独立的离线训练回放，已嵌入逐步训练数据。 |
| [`training_trace_template.html`](visualizations/training_trace_template.html) | 生成训练回放的 HTML 模板。 |
| [`training_loss.svg`](visualizations/training_loss.svg) | 教学训练的批次损失和滑动平均。 |
| [`扫雷神经网络结构图.png`](visualizations/扫雷神经网络结构图.png) | 学习过程中保存的结构示意图。 |
| [`5570k`](visualizations/minesweeper_low_rate_5570k_win_rates.png)、[`7370k`](visualizations/minesweeper_low_rate_7370k_win_rates.png)、[`8070k`](visualizations/minesweeper_low_rate_8070k_win_rates.png) 胜率曲线 | 两组固定棋盘胜率相对各轮起点的变化。 |
