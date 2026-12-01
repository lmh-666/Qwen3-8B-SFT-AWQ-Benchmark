import os
import sys
import json
import math
import contextlib
from typing import List, Dict, Any
import numpy as np

# 关键工程细节：重定向 PyBullet 初始化时的 C++ stdout 日志，防止破坏 MCP stdio JSON-RPC 协议帧
@contextlib.contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

with suppress_stdout():
    import pybullet as p
    import pybullet_data

import imageio
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("PyBullet-Embodied-Sim-Server")


class PhysicsSimEngine:
    def __init__(self):
        with suppress_stdout():
            self.client = p.connect(p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            self.reset_scene(seed=42, difficulty="medium")

    def reset_scene(self, seed: int = 42, difficulty: str = "medium") -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        with suppress_stdout():
            p.resetSimulation()
            p.setGravity(0, 0, -9.81)
            p.loadURDF("plane.urdf")
            p.loadURDF("table/table.urdf", basePosition=[0.5, 0.0, -0.625])
            self.robot_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0.0, 0.0, 0.0], useFixedBase=True)

        self.ee_link_index = 6
        self.num_joints = 7
        self.joint_limits = []
        for i in range(self.num_joints):
            info = p.getJointInfo(self.robot_id, i)
            self.joint_limits.append((info[8], info[9]))  # (lower, upper)

        rest_poses = [0.0, 0.3, 0.0, -1.2, 0.0, 1.0, 0.0]
        for i in range(self.num_joints):
            p.resetJointState(self.robot_id, i, rest_poses[i])

        self.objects: Dict[str, int] = {}
        self.obstacles: List[str] = []
        self.attached_obj: int | None = None
        self.attached_name: str | None = None
        self.frames: List[np.ndarray] = []

        # 随机化目标物与托盘坐标
        target_x = round(float(rng.uniform(0.50, 0.62)), 3)
        target_y = round(float(rng.uniform(-0.28, -0.18)), 3)
        tray_x = round(float(rng.uniform(0.45, 0.58)), 3)
        tray_y = round(float(rng.uniform(0.18, 0.28)), 3)

        self.objects["red_target_cube"] = self._spawn_box([target_x, target_y, 0.03], [0.03, 0.03, 0.03], [0.9, 0.1, 0.1, 1.0])
        self.objects["green_tray"] = self._spawn_box([tray_x, tray_y, 0.01], [0.08, 0.08, 0.01], [0.1, 0.8, 0.2, 1.0])

        # 在起点与终点的连线路径上动态生成高墙障碍物
        mid_x = round((target_x + tray_x) / 2.0 + float(rng.uniform(-0.02, 0.02)), 3)
        mid_y = round((target_y + tray_y) / 2.0 + float(rng.uniform(-0.02, 0.02)), 3)
        obs_half_z = 0.06
        self.objects["blue_obstacle_wall"] = self._spawn_box(
            [mid_x, mid_y, obs_half_z], [0.025, 0.075, obs_half_z], [0.1, 0.3, 0.9, 1.0]
        )
        self.obstacles.append("blue_obstacle_wall")

        if difficulty == "hard":
            # 额外增加第二道侧向干扰障碍物
            obs2_x = round(float(rng.uniform(0.35, 0.45)), 3)
            obs2_y = round(float(rng.uniform(-0.15, 0.15)), 3)
            self.objects["yellow_pillar"] = self._spawn_box([obs2_x, obs2_y, 0.05], [0.025, 0.025, 0.05], [0.9, 0.8, 0.1, 1.0])
            self.obstacles.append("yellow_pillar")

        self.capture_frame()
        return {"status": "reset_ok", "seed": seed, "difficulty": difficulty}

    def _spawn_box(self, pos, half_extents, color) -> int:
        col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
        return p.createMultiBody(baseMass=0.2, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id, basePosition=pos)

    def get_ee_pos(self) -> List[float]:
        state = p.getLinkState(self.robot_id, self.ee_link_index)
        return [round(float(x), 3) for x in state[4]]

    def validate_trajectory_physics(self, target_pos: List[float], safety_margin: float = 0.018) -> Dict[str, Any]:
        """
        基于真实 PyBullet 逆运动学限位 + 物理引擎快照虚拟推演 (Virtual Rollout) + getClosestPoints 网格级碰撞检测
        """
        orn = p.getQuaternionFromEuler([0, math.pi, 0])
        lower = [lim[0] for lim in self.joint_limits]
        upper = [lim[1] for lim in self.joint_limits]
        ranges = [u - l for l, u in self.joint_limits]
        rest = [0.0, 0.3, 0.0, -1.2, 0.0, 1.0, 0.0]

        # 1. 逆运动学求解与关节物理限位校验
        ik_joints = p.calculateInverseKinematics(
            self.robot_id, self.ee_link_index, target_pos, orn,
            lowerLimits=lower, upperLimits=upper, jointRanges=ranges, restPoses=rest,
            maxNumIterations=100, residualThreshold=1e-4
        )
        for idx in range(self.num_joints):
            if not (lower[idx] - 1e-2 <= ik_joints[idx] <= upper[idx] + 1e-2):
                return {
                    "feasible": False,
                    "error_type": "joint_limit_exceeded",
                    "reason": f"关节 J{idx} 求解角度 {ik_joints[idx]:.2f} rad 超出物理限位 [{lower[idx]:.2f}, {upper[idx]:.2f}]"
                }

        # 2. 保存当前物理世界状态快照，沿直线插值推演轨迹碰撞
        state_id = p.saveState()
        start_pos = np.array(self.get_ee_pos())
        end_pos = np.array(target_pos)
        waypoints = [start_pos + alpha * (end_pos - start_pos) for alpha in [0.2, 0.4, 0.6, 0.8, 1.0]]

        collision_info = None
        fk_error = 0.0
        min_clearance_seen = 999.0

        try:
            for step_idx, wp in enumerate(waypoints):
                wp_joints = p.calculateInverseKinematics(self.robot_id, self.ee_link_index, wp.tolist(), orn)
                for j in range(self.num_joints):
                    p.resetJointState(self.robot_id, j, wp_joints[j])

                ee_now = p.getLinkState(self.robot_id, self.ee_link_index)[4]
                if self.attached_obj is not None:
                    p.resetBasePositionAndOrientation(self.attached_obj, [ee_now[0], ee_now[1], ee_now[2] - 0.04], [0, 0, 0, 1])

                if step_idx == len(waypoints) - 1:
                    fk_error = float(np.linalg.norm(np.array(ee_now) - end_pos))

                p.performCollisionDetection()
                for obs_name in self.obstacles:
                    obs_id = self.objects[obs_name]
                    # 检测机械臂本体与障碍物的最近网格距离
                    pts_arm = p.getClosestPoints(bodyA=self.robot_id, bodyB=obs_id, distance=0.10)
                    for pt in pts_arm:
                        if pt[3] < 6:
                            continue
                        dist = pt[8]
                        min_clearance_seen = min(min_clearance_seen, dist)
                        if dist < safety_margin:
                            obs_pos, _ = p.getBasePositionAndOrientation(obs_id)
                            collision_info = (obs_name, [round(x, 3) for x in obs_pos], round(dist, 4))
                            break
                    # 若夹爪正抓持物体，同步检测被抓持物与障碍物的网格碰撞
                    if collision_info is None and self.attached_obj is not None:
                        pts_obj = p.getClosestPoints(bodyA=self.attached_obj, bodyB=obs_id, distance=0.10)
                        for pt in pts_obj:
                            dist = pt[8]
                            min_clearance_seen = min(min_clearance_seen, dist)
                            if dist < safety_margin:
                                obs_pos, _ = p.getBasePositionAndOrientation(obs_id)
                                collision_info = (f"抓持物与{obs_name}", [round(x, 3) for x in obs_pos], round(dist, 4))
                                break
                if collision_info:
                    break
        finally:
            p.restoreState(state_id)
            p.removeState(state_id)

        if fk_error > 0.035:
            return {
                "feasible": False,
                "error_type": "ik_unreachable",
                "reason": f"目标点 {target_pos} 超出机械臂有效工作空间（正运动学位置误差 {fk_error:.3f}m > 0.035m）"
            }

        if collision_info:
            obs_name, obs_pos, dist = collision_info
            return {
                "feasible": False,
                "error_type": "mesh_collision_risk",
                "reason": (
                    f"物理引擎网格碰撞预警：轨迹将与 {obs_name}（中心位置 {obs_pos}）发生干涉，"
                    f"最小安全余量仅 {dist}m（低于安全阈值 {safety_margin}m）。"
                    f"请先规划中间航点抬升至安全越障高度 z >= 0.26m，水平越过障碍物后再下降。"
                )
            }

        return {
            "feasible": True,
            "min_obstacle_clearance_m": round(min_clearance_seen, 4) if min_clearance_seen < 900 else "safe(>0.1m)",
            "message": "逆运动学与网格级碰撞推演通过，轨迹安全"
        }

    def capture_frame(self):
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.48, 0.0, 0.1], distance=1.15, yaw=50, pitch=-32, roll=0, upAxisIndex=2
        )
        proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=640 / 480, nearVal=0.1, farVal=3.0)
        _, _, rgb, _, _ = p.getCameraImage(640, 480, view_matrix, proj_matrix, renderer=p.ER_TINY_RENDERER)
        self.frames.append(np.reshape(rgb, (480, 640, 4))[:, :, :3].astype(np.uint8))

    def move_smooth(self, target_pos: List[float], steps: int = 120):
        orn = p.getQuaternionFromEuler([0, math.pi, 0])
        joint_poses = p.calculateInverseKinematics(self.robot_id, self.ee_link_index, target_pos, orn)
        for step in range(steps):
            for i in range(self.num_joints):
                p.setJointMotorControl2(self.robot_id, i, p.POSITION_CONTROL, targetPosition=joint_poses[i], force=250)
            p.stepSimulation()
            if self.attached_obj is not None:
                ee_pos = self.get_ee_pos()
                p.resetBasePositionAndOrientation(self.attached_obj, [ee_pos[0], ee_pos[1], ee_pos[2] - 0.04], [0, 0, 0, 1])
            if step % 10 == 0:
                self.capture_frame()


sim = PhysicsSimEngine()


# ==========================================
# 标准 MCP Tools 注册暴露
# ==========================================
@mcp.tool()
def reset_simulation_scene(seed: int = 42, difficulty: str = "medium") -> str:
    """重置物理仿真环境并按随机种子生成新的桌面障碍物布局（仅供评测框架初始化使用）"""
    res = sim.reset_scene(seed=seed, difficulty=difficulty)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def get_scene_state() -> str:
    """感知环境：获取机械臂末端当前三维坐标，以及工作台上所有目标物体与障碍物的精确坐标与半尺寸"""
    objs = {}
    for name, body_id in sim.objects.items():
        pos, _ = p.getBasePositionAndOrientation(body_id)
        aabb_min, aabb_max = p.getAABB(body_id)
        size = [round(aabb_max[i] - aabb_min[i], 3) for i in range(3)]
        objs[name] = {
            "position": [round(float(x), 3) for x in pos],
            "bounding_box_size": size,
            "is_obstacle": name in sim.obstacles
        }
    return json.dumps({
        "status": "success",
        "ee_position": sim.get_ee_pos(),
        "attached_object": sim.attached_name,
        "objects": objs
    }, ensure_ascii=False)


@mcp.tool()
def check_physical_feasibility(target_x: float, target_y: float, target_z: float) -> str:
    """仿真在环校验（Sim-in-the-Loop）：在真实移动前预演轨迹，基于逆运动学限位与网格级最近点距离检测障碍物碰撞"""
    res = sim.validate_trajectory_physics([target_x, target_y, target_z])
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def move_to(target_x: float, target_y: float, target_z: float, enforce_safety_guard: bool = True) -> str:
    """控制机械臂末端平滑移动到指定三维坐标 (target_x, target_y, target_z)"""
    if enforce_safety_guard:
        check = sim.validate_trajectory_physics([target_x, target_y, target_z])
        if not check["feasible"]:
            return json.dumps({"status": "blocked_by_physics_guard", "reason": check["reason"]}, ensure_ascii=False)
    sim.move_smooth([target_x, target_y, target_z])
    return json.dumps({"status": "success", "current_ee_pos": sim.get_ee_pos()}, ensure_ascii=False)


@mcp.tool()
def grasp_object(object_name: str) -> str:
    """闭合夹爪抓取指定目标物体（要求末端执行器距离物体中心 <= 0.10m）"""
    if object_name not in sim.objects or object_name in sim.obstacles:
        return json.dumps({"status": "error", "message": f"非法或不可抓取目标: {object_name}"}, ensure_ascii=False)
    obj_id = sim.objects[object_name]
    obj_pos, _ = p.getBasePositionAndOrientation(obj_id)
    ee_pos = sim.get_ee_pos()
    dist = math.dist(ee_pos, obj_pos)
    if dist > 0.10:
        return json.dumps({"status": "error", "message": f"抓取距离过远（当前 {dist:.3f}m > 0.10m），请先下降至物体正上方"}, ensure_ascii=False)
    sim.attached_obj = obj_id
    sim.attached_name = object_name
    sim.capture_frame()
    return json.dumps({"status": "success", "message": f"已成功抓取 {object_name}"}, ensure_ascii=False)


@mcp.tool()
def release_object() -> str:
    """张开夹爪释放当前物体，并校验是否成功落入绿色托盘目标区域"""
    if sim.attached_obj is None:
        return json.dumps({"status": "error", "message": "夹爪当前未持握任何物体"}, ensure_ascii=False)
    released_id = sim.attached_obj
    sim.attached_obj = None
    sim.attached_name = None
    for _ in range(20):
        p.stepSimulation()
    sim.capture_frame()

    obj_pos, _ = p.getBasePositionAndOrientation(released_id)
    tray_pos, _ = p.getBasePositionAndOrientation(sim.objects["green_tray"])
    xy_err = math.hypot(obj_pos[0] - tray_pos[0], obj_pos[1] - tray_pos[1])
    task_solved = xy_err <= 0.09
    return json.dumps({
        "status": "success",
        "task_solved": task_solved,
        "xy_error_to_tray_m": round(xy_err, 3),
        "message": "物体已精准落入绿色托盘，任务达成！" if task_solved else f"物体已释放，但偏离托盘中心 {xy_err:.3f}m"
    }, ensure_ascii=False)


@mcp.tool()
def export_episode_gif(filepath: str = "/root/autodl-tmp/embodied_planner/mcp_embodied_demo.gif") -> str:
    """导出当前仿真回合的可视化 GIF 动图"""
    if sim.frames:
        imageio.mimsave(filepath, sim.frames, fps=10)
    return json.dumps({"status": "saved", "filepath": filepath, "frame_count": len(sim.frames)}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
