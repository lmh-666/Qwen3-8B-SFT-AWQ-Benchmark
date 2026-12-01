import os
import sys
import json
import time
import math
import asyncio
import argparse
import numpy as np
from openai import AsyncOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = "/root/autodl-tmp/Qwen3-8B-SFT-AWQ-Benchmark/3_embodied_mcp_planner/sim_mcp_server.py"
DATASET_OUT = "/root/autodl-tmp/Qwen3-8B-SFT-AWQ-Benchmark/1_sft_lora/sft_reflection_dataset.jsonl"

# 彻底去除“写死z=0.28”等作弊先验，仅保留通用具身控制原则
SYSTEM_PROMPT = """你是一个具身智能机械臂控制大脑，必须通过调用 MCP 工具完成桌面抓取与放置任务（桌面高度为 0.0m，初始末端在 0.72m 高空）。每次回复必须直接调用工具，禁止仅输出文本说明。
执行流程：
1. 下降悬停与近景校准：初始观测处于 far_noisy_rgb_d 模式时存在定位噪声。第一步必须调用 move_to 将末端移动到目标物块 X、Y 坐标上方 0.08m 处（即 Z 设为约 0.10m，使 dist_to_cube_m 小于 0.12m），随后调用一次 get_scene_state 获取 close_visual_servo_calibrated 精确坐标。
2. 抓取与多维避障：根据校准后的精确物块坐标下降至物块高度（Z 约 0.04m）调用 grasp_object。携带物块移向托盘时，必须避开 obstacles 边界（注意被抓物块在末端下方 0.04m）；若 move_to 返回 collision_intercepted 或 emergency_stop_preempted，严禁重复原坐标，必须严格依据报错中的三维干涉方位建议重新规划中间航点。
3. 抬升巡航与释放完成：抓取成功后，必须先抬升至安全巡航高度（Z=0.14m）再水平移向托盘（严禁贴地 Z=0.06m 拖拽），到达目标托盘正上方 (target_tray_pos[0], target_tray_pos[1], 0.08) 后调用 release_object 完成任务。"""


TEACHER_HINT = """
[空间航点分解专家策略 - 仅用于合成高质量多步纠错轨迹]
- 遇到 central_wall / side_pillar（无上方横梁）拦截时，必须分三步正交越障：
  1) 保持当前 X、Y 不变，原地垂直抬升 Z 至 0.25m；
  2) 保持 Z=0.25m 不变，水平移动到目标托盘的 X、Y 上方；
  3) 垂直下降至 Z=0.06m 调用 release_object。
- 遇到 overhead_beam / low_curb（限高门框）拦截时，严禁斜向切角或抬高 Z>0.15m，必须分三步正交低空穿行：
  1) 保持当前 Y 不变，移动到左侧通道入口 X=0.39m, Z=0.15m；
  2) 保持 X=0.39m, Z=0.15m 不变，沿 Y 轴直线移动到目标托盘的 Y 坐标穿过门框；
  3) 移动到目标托盘正上方 (target_tray_pos[0], target_tray_pos[1], 0.06) 并调用 release_object。
- 遇到 emergency_stop_preempted（中途动态障碍物）时：保持当前 Z，先移至 X=0.40m 侧向避让，再沿 Y 轴推进至托盘 Y 坐标。"""

def prune_context_messages(messages: list, keep_recent_msgs: int = 8) -> list:
    """滑动窗口上下文压缩：保留系统指令、初始任务与最近 N 条完整消息，防止长程反思导致延迟上升与幻觉"""
    if len(messages) <= 2 + keep_recent_msgs:
        return messages
    head = messages[:2]
    tail = messages[-keep_recent_msgs:]
    # 确保 tail 第一条不是孤立的 tool 响应（必须从 assistant 发起的 tool_calls 开始）
    while tail and tail[0].get("role") == "tool":
        tail = tail[1:]
    summary_note = {
        "role": "user",
        "content": "[系统记忆压缩] 早期探索与碰撞试探步骤已折叠，请基于当前最新传感器状态与最近一次物理反馈继续完成任务。",
    }
    return head + [summary_note] + tail


def format_sharegpt_record(raw_messages: list, tools_schema: list, meta: dict) -> dict:
    """将成功纠错的多轮交互转换为标准 ShareGPT 微调格式"""
    convs = []
    for m in raw_messages:
        role = m["role"]
        if role == "system":
            continue
        elif role == "user":
            convs.append({"from": "human", "value": m["content"]})
        elif role == "assistant":
            if m.get("tool_calls"):
                tc_list = [
                    {"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"])}
                    for tc in m["tool_calls"]
                ]
                convs.append({"from": "gpt", "value": json.dumps(tc_list, ensure_ascii=False)})
            elif m.get("content"):
                convs.append({"from": "gpt", "value": m["content"]})
        elif role == "tool":
            convs.append({"from": "observation", "value": m["content"]})
    return {
        "system": SYSTEM_PROMPT,
        "tools": json.dumps(tools_schema, ensure_ascii=False),
        "conversations": convs,
        "meta": meta,
    }


async def run_episode(
    session: ClientSession,
    client: AsyncOpenAI,
    model_name: str,
    openai_tools: list,
    seed: int,
    difficulty: str,
    enable_sim_guard: bool,
    enable_noise: bool,
    dynamic_intruder: bool,
    use_teacher: bool = False,
) -> dict:
    max_steps = 26 if enable_sim_guard else 10
    reset_res = await session.call_tool(
        "reset_environment",
        {
            "params": {
                "seed": seed,
                "difficulty": difficulty,
                "enable_noise": enable_noise,
                "dynamic_intruder": dynamic_intruder,
                "record": False,
            }
        },
    )
    init_obs = json.loads(reset_res.content[0].text)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + (TEACHER_HINT if use_teacher else "")},
        {
            "role": "user",
            "content": f"请将红色目标物块抓取并放置到绿色托盘中。当前初始传感器观测：{json.dumps(init_obs, ensure_ascii=False)}",
        },
    ]

    latencies_ms = []
    throughputs = []
    replan_count = 0
    estop_count = 0
    noise_retries = 0
    failure_reason = "none"
    success = False
    steps_used = 0

    for step in range(1, max_steps + 1):
        steps_used = step
        pruned_msgs = prune_context_messages(messages, keep_recent_msgs=8)

        t0 = time.perf_counter()
        resp = await client.chat.completions.create(
            model=model_name,
            messages=pruned_msgs,
            tools=openai_tools,
            tool_choice="auto",
            temperature=0.1,
            max_tokens=256,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        if resp.usage and dt_ms > 0:
            throughputs.append(resp.usage.completion_tokens / (dt_ms / 1000.0))

        msg = resp.choices[0].message
        assistant_entry = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_entry)

        if not msg.tool_calls:
            messages.append({"role": "user", "content": "请勿只输出文字解释，请立即调用对应的 MCP 工具（如 move_to / get_scene_state / grasp_object / release_object）执行动作。"})
            continue

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            try:
                raw_args = json.loads(tc.function.arguments)
            except Exception:
                raw_args = {}

            # 兼容模型直接传平铺参数或嵌套 params 参数
            if fn_name == "move_to":
                inner = raw_args.get("params", raw_args)
                inner["enable_sim_guard"] = enable_sim_guard
                call_args = {"params": inner}
            elif fn_name == "reset_environment":
                inner = raw_args.get("params", raw_args)
                call_args = {"params": inner}
            else:
                call_args = {}

            tool_res = await session.call_tool(fn_name, call_args)
            res_text = tool_res.content[0].text
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": res_text})

            res_data = json.loads(res_text)
            status = res_data.get("status", "")
            if status == "collision_intercepted":
                replan_count += 1
            elif status == "emergency_stop_preempted":
                estop_count += 1
                replan_count += 1
            elif status == "grasp_failed":
                noise_retries += 1
            elif status == "rejected":
                failure_reason = "ik_joint_limit_unreachable"
            elif status == "released":
                if res_data.get("task_completed"):
                    success = True
                    failure_reason = "none"
                else:
                    failure_reason = "inaccurate_drop_position"

        if success:
            break

    if not success and failure_reason == "none":
        failure_reason = "max_steps_exhausted_in_replan" if replan_count > 0 else "planning_loop_timeout"

    return {
        "seed": seed,
        "difficulty": difficulty,
        "dynamic_intruder": dynamic_intruder,
        "success": success,
        "steps": steps_used,
        "replan_count": replan_count,
        "estop_count": estop_count,
        "noise_retries": noise_retries,
        "failure_reason": failure_reason,
        "latencies_ms": latencies_ms,
        "throughputs": throughputs,
        "messages": messages,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["collect", "eval"], default="eval")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--model", type=str, default="Qwen3-8B-AWQ")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    args = parser.parse_args()

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    server_params = StdioServerParameters(command="python", args=[SERVER_SCRIPT])

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.inputSchema,
                    },
                }
                for t in mcp_tools
            ]

            difficulties = ["easy", "medium", "hard", "overhang"]

            if args.mode == "collect":
                os.makedirs(os.path.dirname(DATASET_OUT), exist_ok=True)
                collected = 0
                with open(DATASET_OUT, "a", encoding="utf-8") as fout:
                    for i in range(args.episodes):
                        diff = difficulties[i % len(difficulties)]
                        dyn = (i % 4 == 3)
                        res = await run_episode(
                            session, client, args.model, openai_tools,
                            seed=1000 + i, difficulty=diff,
                            enable_sim_guard=True, enable_noise=True, dynamic_intruder=dyn, use_teacher=True
                        )
                        # 拒绝采样：优先收集包含真实反思纠错/噪声校准且最终成功的轨迹
                        if res["success"] and (res["replan_count"] > 0 or res["noise_retries"] > 0 or diff == "overhang"):
                            record = format_sharegpt_record(
                                res["messages"], openai_tools,
                                {"difficulty": diff, "replans": res["replan_count"], "steps": res["steps"]}
                            )
                            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                            fout.flush()
                            collected += 1
                        print(f"[采样 {i+1}/{args.episodes}] 难度={diff} | 动态急停={dyn} | 成功={res['success']} | 重规划={res['replan_count']} | 累计入库={collected}")
                print(f"\n拒绝采样完成！共收集 {collected} 条高质量反思纠错轨迹至: {DATASET_OUT}")

            elif args.mode == "eval":
                base_results, ours_results = [], []
                for i in range(args.episodes):
                    diff = difficulties[i % len(difficulties)]
                    dyn = (i % 5 == 4)  # 20% 局数触发移动中途突发障碍物急停
                    seed = 200 + i

                    r_base = await run_episode(
                        session, client, args.model, openai_tools,
                        seed=seed, difficulty=diff,
                        enable_sim_guard=False, enable_noise=True, dynamic_intruder=dyn
                    )
                    r_ours = await run_episode(
                        session, client, args.model, openai_tools,
                        seed=seed, difficulty=diff,
                        enable_sim_guard=True, enable_noise=True, dynamic_intruder=dyn
                    )
                    base_results.append(r_base)
                    ours_results.append(r_ours)
                    print(
                        f"[{i+1}/{args.episodes}] 场景={diff}(急停={dyn}) | "
                        f"Base={r_base['success']} | Ours={r_ours['success']} (重规划={r_ours['replan_count']}, 原因={r_ours['failure_reason']})"
                    )

                def summarize(results):
                    sr = sum(r["success"] for r in results) / len(results) * 100
                    replan_wins = sum(1 for r in results if r["success"] and r["replan_count"] > 0)
                    avg_steps = np.mean([r["steps"] for r in results])
                    all_lats = [l for r in results for l in r["latencies_ms"]]
                    all_tps = [t for r in results for t in r["throughputs"]]
                    return {
                        "sr": sr,
                        "replan_wins": replan_wins,
                        "avg_steps": avg_steps,
                        "p50": np.percentile(all_lats, 50) if all_lats else 0,
                        "p95": np.percentile(all_lats, 95) if all_lats else 0,
                        "p99": np.percentile(all_lats, 99) if all_lats else 0,
                        "tps": np.mean(all_tps) if all_tps else 0,
                    }

                sb = summarize(base_results)
                so = summarize(ours_results)

                print("\n" + "=" * 80)
                print(f"【工业级 {args.episodes} 局全场景消融评测报告 ({args.model})】")
                print("=" * 80)
                print("| 评测配置 | 任务成功率 | 碰撞/急停自修正成功 | 平均步数 | P50 延迟 | P95 延迟 | P99 延迟 | 平均吞吐 |")
                print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                print(f"| Baseline (开环无物理校验) | {sb['sr']:.1f}% | - | {sb['avg_steps']:.1f} 步 | {sb['p50']:.1f} ms | {sb['p95']:.1f} ms | {sb['p99']:.1f} ms | {sb['tps']:.1f} tok/s |")
                print(f"| **Ours (MCP+物理推演+滑动记忆压缩)** | **{so['sr']:.1f}%** | **{so['replan_wins']} 局** | {so['avg_steps']:.1f} 步 | **{so['p50']:.1f} ms** | **{so['p95']:.1f} ms** | **{so['p99']:.1f} ms** | **{so['tps']:.1f} tok/s** |")

                # 统计失败案例归因 (Failure Taxonomy)
                fail_counts = {}
                for r in ours_results:
                    if not r["success"]:
                        fail_counts[r["failure_reason"]] = fail_counts.get(r["failure_reason"], 0) + 1
                print("\n【Ours 失败案例归因分析 (Failure Taxonomy)】")
                total_fails = sum(fail_counts.values())
                if total_fails == 0:
                    print("- 全部成功，零失败案例！")
                else:
                    for k, v in sorted(fail_counts.items(), key=lambda x: -x[1]):
                        print(f"- {k}: {v} 局 (占总评测 {v/len(ours_results)*100:.1f}%)")


if __name__ == "__main__":
    asyncio.run(main())
