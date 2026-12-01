# Qwen3-8B-Edge-Embodied-Brain: SFT、AWQ 量化加速与 MCP 具身任务规划闭环

本项目构建了一套面向端侧受限算力（如 Jetson Orin / 单卡消费级 GPU）的**具身智能高层决策大脑全链路工程**：涵盖 **LoRA 领域微调 -> AWQ W4A16 4-bit 量化与 vLLM 推理加速 -> 基于 MCP 协议的 PyBullet 物理在环（Sim-in-the-Loop）任务规划与反思重规划闭环**。

## 1. 全链路系统架构
* **端侧模型压缩与高吞吐推理（vLLM + AWQ）：** 将 Qwen3-8B 显存占用从 16.0 GB 压缩至 **5.7 GB**，开启 `--enable-auto-tool-choice` 并关闭冗余思考链，将端侧单步动作规划延迟控制在 **365.5 ms**（吞吐率 **121.2 tokens/s**）。
* **硬件无关解耦架构（MCP Client-Server）：** 通过标准 Model Context Protocol（JSON-RPC over stdio）解耦高层认知大脑与底层执行器，支持规划引擎零修改切换 PyBullet 仿真器与真机 ROS2 节点。
* **仿真在环物理校验与反思闭环（Sim-in-the-Loop）：** 基于 PyBullet 内存状态快照（`saveState`）进行虚拟轨迹推演，校验 7 轴逆运动学（IK）关节限位与网格级最近点距离（`getClosestPoints`），拦截碰撞风险并将物理干涉反馈回传模型触发越障重规划。

## 2. 具身多场景消融评测基准（Benchmark）
在 10 组随机生成目标位姿与多障碍物干扰的桌面操作场景（Medium 单墙体 / Hard 双障碍）下对比测试：

| 评测配置 (Qwen3-8B-AWQ) | 任务成功率 | 触发碰撞自修正成功局数 | 平均规划步数 | 单步平均延迟 | 推理吞吐率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (开环无物理校验) | 0.0% | - | 5.8 步 | 306.1 ms | 128.3 tok/s |
| **Ours (MCP + 网格碰撞校验 + 反思重规划)** | **80.0%** | **6 局** | 15.7 步 | **365.5 ms** | **121.2 tok/s** |

![Embodied MCP Planner Demo](3_embodied_mcp_planner/assets/mcp_embodied_demo.gif)

## 3. 核心模块说明
* `1_sft_lora/`：LoRA 监督微调与权重合并
* `2_quantization_deploy/`：AWQ W4A16 量化与 vLLM 吞吐压测
* `3_embodied_mcp_planner/`：MCP 具身规划 Server (`sim_mcp_server.py`) 与多场景消融评测 (`benchmark_eval.py`)
