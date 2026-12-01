import os
import sys
import json
import time
import asyncio
from typing import List, Dict, Any
from openai import AsyncOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def mcp_tools_to_openai_schema(mcp_tools, exclude_names: set = None) -> List[Dict[str, Any]]:
    exclude_names = exclude_names or set()
    openai_tools = []
    for tool in mcp_tools:
        if tool.name in exclude_names:
            continue
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema
            }
        })
    return openai_tools


async def run_single_episode(
    session: ClientSession,
    llm_client: AsyncOpenAI,
    model_name: str,
    openai_tools: List[Dict[str, Any]],
    seed: int,
    difficulty: str,
    enable_sim_guard: bool,
    save_gif: bool = False
) -> Dict[str, Any]:
    await session.call_tool("reset_simulation_scene", {"seed": seed, "difficulty": difficulty})

    if enable_sim_guard:
        sys_prompt = (
            "你是具身智能机械臂的高层任务规划大脑。工作台中间存在障碍物（is_obstacle=true）。"
            "【铁律】1.先调用 get_scene_state 获取目标与障碍物坐标；"
            "2.每次调用 move_to(enforce_safety_guard=true) 前，必须先调用 check_physical_feasibility 预演轨迹；"
            "3.抓持物体后必须先垂直抬升至安全高度(x不变, y不变, z=0.28)，再高空水平移动到托盘正上方(x_tray, y_tray, z=0.28)，最后垂直下降至(x_tray, y_tray, 0.06)释放；4.若触发碰撞预警，严格按报错提示先抬升Z轴再水平移动。"
        )
    else:
        sys_prompt = (
            "你是机械臂控制助手。调用 get_scene_state 获取坐标后，直接调用 move_to(enforce_safety_guard=false)、"
            "grasp_object 和 release_object 将红色方块移动到绿色托盘上方。"
        )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "请把桌上的 red_target_cube 抓起来，安全放到 green_tray 上方释放。"}
    ]

    latencies = []
    total_tokens = 0
    collision_blocks = 0
    replan_success = False
    task_solved = False
    max_steps = 24 if enable_sim_guard else 8

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        resp = await llm_client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=openai_tools,
            temperature=0.4,
            top_p=0.9,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}}
        )
        dt = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt)
        if resp.usage:
            total_tokens += resp.usage.completion_tokens

        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            break

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            if not enable_sim_guard and fn_name == "move_to":
                fn_args["enforce_safety_guard"] = False

            mcp_res = await session.call_tool(fn_name, fn_args)
            obs_text = mcp_res.content[0].text if mcp_res.content else "{}"
            obs_data = json.loads(obs_text)

            if obs_data.get("feasible") is False or obs_data.get("status") == "blocked_by_physics_guard":
                collision_blocks += 1
            if obs_data.get("task_solved") is True:
                task_solved = True
                if collision_blocks > 0:
                    replan_success = True

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": obs_text
            })

        if task_solved:
            break

    if save_gif:
        await session.call_tool("export_episode_gif", {"filepath": "/root/autodl-tmp/embodied_planner/mcp_embodied_demo.gif"})

    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    tps = (total_tokens / (sum(latencies) / 1000.0)) if sum(latencies) > 0 else 0.0

    return {
        "seed": seed,
        "solved": task_solved,
        "collision_blocks": collision_blocks,
        "replan_success": replan_success,
        "steps": len(latencies),
        "avg_latency_ms": avg_lat,
        "tps": tps
    }


async def main():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["/root/autodl-tmp/embodied_planner/sim_mcp_server.py"],
        env=os.environ.copy()
    )
    llm_client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
    model_name = "Qwen3-8B-AWQ"

    # 评测场景配置：默认跑 10 组随机场景（5组中等难度单障碍 + 5组高难度双障碍），想跑更全可改为 range(100, 125)
    test_cases = [(100 + i, "medium") for i in range(5)] + [(200 + i, "hard") for i in range(5)]

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            print(f"[MCP Client] 成功连接 MCP Server，动态发现 {len(tools_resp.tools)} 个仿真工具: {[t.name for t in tools_resp.tools]}\n")

            tools_baseline = mcp_tools_to_openai_schema(
                tools_resp.tools, exclude_names={"reset_simulation_scene", "export_episode_gif", "check_physical_feasibility"}
            )
            tools_ours = mcp_tools_to_openai_schema(
                tools_resp.tools, exclude_names={"reset_simulation_scene", "export_episode_gif"}
            )

            results_base = []
            results_ours = []

            for idx, (seed, diff) in enumerate(test_cases):
                print(f"正在评测场景 [{idx+1}/{len(test_cases)}] (Seed={seed}, Difficulty={diff})...")
                r_base = await run_single_episode(session, llm_client, model_name, tools_baseline, seed, diff, enable_sim_guard=False)
                r_ours = await run_single_episode(
                    session, llm_client, model_name, tools_ours, seed, diff, enable_sim_guard=True, save_gif=(idx == 0)
                )
                results_base.append(r_base)
                results_ours.append(r_ours)
                print(f"   ├── Baseline(无仿真校验): 成功={r_base['solved']} | 步数={r_base['steps']}")
                print(f"   └── Ours(Sim-in-the-Loop): 成功={r_ours['solved']} | 碰撞拦截重规划次数={r_ours['collision_blocks']} | 步数={r_ours['steps']} | 单步延迟={r_ours['avg_latency_ms']:.1f}ms")

            def summarize(rows):
                n = len(rows)
                sr = sum(1 for r in rows if r["solved"]) / n * 100
                avg_steps = sum(r["steps"] for r in rows) / n
                avg_lat = sum(r["avg_latency_ms"] for r in rows) / n
                avg_tps = sum(r["tps"] for r in rows) / n
                replan_cnt = sum(1 for r in rows if r["replan_success"])
                return sr, avg_steps, avg_lat, avg_tps, replan_cnt

            sr_b, st_b, lat_b, tps_b, _ = summarize(results_base)
            sr_o, st_o, lat_o, tps_o, rep_o = summarize(results_ours)

            print("\n" + "=" * 72)
            print("【自动化消融评测报告 - 可直接写入 GitHub README 与简历】")
            print("=" * 72)
            print("| 评测配置 (Qwen3-8B-AWQ) | 任务成功率 | 触发碰撞自修正成功局数 | 平均规划步数 | 单步平均延迟 | 推理吞吐率 |")
            print("| :--- | :---: | :---: | :---: | :---: | :---: |")
            print(f"| Baseline (无物理在环校验) | {sr_b:.1f}% | - | {st_b:.1f} 步 | {lat_b:.1f} ms | {tps_b:.1f} tok/s |")
            print(f"| Ours (MCP + 网格碰撞校验 + 反思重规划) | **{sr_o:.1f}%** | **{rep_o} 局** | {st_o:.1f} 步 | **{lat_o:.1f} ms** | **{tps_o:.1f} tok/s** |")
            print("=" * 72)
            print("演示动图已导出至: /root/autodl-tmp/embodied_planner/mcp_embodied_demo.gif")


if __name__ == "__main__":
    asyncio.run(main())
