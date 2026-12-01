import os
import sys
import json
import math
import contextlib
import numpy as np
import pybullet as p
import pybullet_data
from pydantic import BaseModel, Field
from mcp.server.fastmcp import FastMCP

@contextlib.contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


mcp = FastMCP("Embodied-Sim-Server-V2")


class EmbodiedSimEnv:
    def __init__(self):
        with suppress_stdout():
            self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.robot_id = None
        self.cube_id = None
        self.tray_id = None
        self.obstacles = []
        self.grasped = False
        self.constraint_id = None
        self.difficulty = "medium"
        self.enable_noise = True
        self.dynamic_intruder = False
        self.intruder_spawned = False
        self.rng = np.random.default_rng(42)
        self.frames = []
        self.record_video = False
        self.episode_stats = {"collisions_prevented": 0, "estops_triggered": 0}

    def reset(
        self,
        seed: int = 42,
        difficulty: str = "medium",
        enable_noise: bool = True,
        dynamic_intruder: bool = False,
        record: bool = False,
    ):
        self.rng = np.random.default_rng(seed)
        self.difficulty = difficulty
        self.enable_noise = enable_noise
        self.dynamic_intruder = dynamic_intruder
        self.intruder_spawned = False
        self.grasped = False
        self.constraint_id = None
        self.obstacles = []
        self.frames = []
        self.record_video = record
        self.episode_stats = {"collisions_prevented": 0, "estops_triggered": 0}

        with suppress_stdout():
            p.resetSimulation()
            p.setGravity(0, 0, -9.81)
            p.loadURDF("plane.urdf")
            self.robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

            init_joints = [0.0, 0.3, 0.0, -1.2, 0.0, 1.0, 0.0]
            for j in range(7):
                p.resetJointState(self.robot_id, j, init_joints[j])

            cube_x = float(self.rng.uniform(0.45, 0.58))
            cube_y = float(self.rng.uniform(-0.26, -0.16))
            tray_x = float(self.rng.uniform(0.45, 0.58))
            tray_y = float(self.rng.uniform(0.18, 0.28))

            cube_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02])
            cube_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02], rgbaColor=[0.9, 0.2, 0.2, 1.0])
            self.cube_id = p.createMultiBody(0.1, cube_col, cube_vis, [cube_x, cube_y, 0.02])

            tray_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.005])
            tray_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.005], rgbaColor=[0.2, 0.7, 0.3, 1.0])
            self.tray_id = p.createMultiBody(0, tray_col, tray_vis, [tray_x, tray_y, 0.005])

            mid_x = (cube_x + tray_x) / 2.0
            mid_y = (cube_y + tray_y) / 2.0

            if difficulty in ["medium", "hard"]:
                self._add_box("central_wall", [mid_x, mid_y, 0.06], [0.025, 0.08, 0.06], [0.2, 0.4, 0.8, 0.85])
            if difficulty == "hard":
                obs2_x = float(self.rng.uniform(0.38, 0.62))
                obs2_y = float(mid_y + self.rng.uniform(0.08, 0.13))
                self._add_box("side_pillar", [obs2_x, obs2_y, 0.055], [0.025, 0.025, 0.055], [0.8, 0.5, 0.1, 0.85])
            elif difficulty == "overhang":
                self._add_box("overhead_beam", [mid_x, mid_y, 0.25], [0.14, 0.08, 0.02], [0.7, 0.15, 0.6, 0.85])
                self._add_box("low_curb", [mid_x + 0.02, mid_y + 0.02, 0.02], [0.02, 0.05, 0.02], [0.2, 0.4, 0.8, 0.85])

            for _ in range(30):
                p.stepSimulation()
            self._capture_frame()

        return self.get_observation()

    def _add_box(self, name: str, pos: list, half_extents: list, rgba: list):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=rgba)
        body_id = p.createMultiBody(0, col, vis, pos)
        self.obstacles.append({"id": body_id, "name": name, "pos": pos, "half_extents": half_extents})

    def _capture_frame(self):
        if not self.record_video:
            return
        view_mat = p.computeViewMatrixFromYawPitchRoll([0.48, 0.0, 0.12], 1.15, 48, -32, 0, 2)
        proj_mat = p.computeProjectionMatrixFOV(55, 1.33, 0.1, 3.0)
        _, _, rgb, _, _ = p.getCameraImage(480, 360, view_mat, proj_mat, renderer=p.ER_TINY_RENDERER)
        frame = np.reshape(rgb, (360, 480, 4))[:, :, :3].astype(np.uint8)
        self.frames.append(frame)

    def get_ee_pos(self) -> list:
        state = p.getLinkState(self.robot_id, 6)
        return [round(float(v), 4) for v in state[4]]

    def get_observation(self) -> dict:
        ee_pos = self.get_ee_pos()
        true_cube, _ = p.getBasePositionAndOrientation(self.cube_id)
        true_tray, _ = p.getBasePositionAndOrientation(self.tray_id)

        dist_to_cube = math.dist(ee_pos, true_cube)
        if self.enable_noise and not self.grasped:
            sigma = 0.015 if dist_to_cube > 0.12 else 0.002
            noise = self.rng.normal(0.0, sigma, size=3)
            obs_cube = [round(float(true_cube[i] + noise[i]), 4) for i in range(3)]
            obs_cube[2] = max(0.02, obs_cube[2])
            sensor_mode = "far_noisy_rgb_d" if dist_to_cube > 0.12 else "close_visual_servo_calibrated"
        else:
            obs_cube = [round(float(v), 4) for v in true_cube]
            sensor_mode = "grasped_proprioception" if self.grasped else "ground_truth"

        obs_obstacles = []
        for obs in self.obstacles:
            p_obs, _ = p.getBasePositionAndOrientation(obs["id"])
            he = obs["half_extents"]
            obs_obstacles.append({
                "name": obs["name"],
                "center": [round(float(v), 4) for v in p_obs],
                "bounds_xyz": {
                    "x": [round(p_obs[0] - he[0], 3), round(p_obs[0] + he[0], 3)],
                    "y": [round(p_obs[1] - he[1], 3), round(p_obs[1] + he[1], 3)],
                    "z": [round(p_obs[2] - he[2], 3), round(p_obs[2] + he[2], 3)],
                },
            })

        return {
            "difficulty": self.difficulty,
            "end_effector_pos": ee_pos,
            "target_cube_pos": obs_cube,
            "dist_to_cube_m": round(dist_to_cube, 4),
            "sensor_precision_mode": sensor_mode,
            "target_tray_pos": [round(float(v), 4) for v in true_tray],
            "is_grasped": self.grasped,
            "obstacles": obs_obstacles,
            "task_completed": self._check_success(),
        }

    def _check_success(self) -> bool:
        if self.grasped:
            return False
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube_id)
        tray_pos, _ = p.getBasePositionAndOrientation(self.tray_id)
        xy_dist = math.hypot(cube_pos[0] - tray_pos[0], cube_pos[1] - tray_pos[1])
        return xy_dist < 0.075 and cube_pos[2] < 0.105

    def _diagnose_3d_clearance(self, margin: float = 0.016) -> tuple[bool, str]:
        for obs in self.obstacles:
            obs_id = obs["id"]
            obs_name = obs["name"]
            obs_pos, _ = p.getBasePositionAndOrientation(obs_id)
            he = obs["half_extents"]

            pts_arm = p.getClosestPoints(self.robot_id, obs_id, distance=margin)
            for pt in pts_arm:
                if pt[3] < 6:
                    continue
                dist = pt[8]
                if dist < margin:
                    return False, self._format_escape_advice(obs_name, obs_pos, he, pt[5], dist)

            if self.grasped:
                pts_cube = p.getClosestPoints(self.cube_id, obs_id, distance=margin)
                for pt in pts_cube:
                    dist = pt[8]
                    if dist < margin:
                        return False, self._format_escape_advice(obs_name, obs_pos, he, pt[5], dist)

        return True, "OK"

    def _format_escape_advice(self, name: str, obs_pos: tuple, he: list, pt_pos: tuple, dist: float) -> str:
        top_z = round(obs_pos[2] + he[2], 3)
        bot_z = round(obs_pos[2] - he[2], 3)
        min_x = round(obs_pos[0] - he[0], 3)
        max_x = round(obs_pos[0] + he[0], 3)
        safe_x = 0.39

        if "overhead" in name or "low_curb" in name:
            return (
                f"限高门框({name}, 横梁下沿Z={bot_z}m, 地坎X范围=[{min_x}, {max_x}])干涉！严禁斜向切角或抬高Z>0.15m。"
                f"请严格按两步正交穿行：第一步保持当前Y不变，移至通道入口(X={safe_x}m, Z=0.15m)；"
                f"第二步保持X={safe_x}m和Z=0.15m不变，仅将Y移动到目标托盘的Y坐标穿过门框，最后再对齐托盘X/Y下降释放。"
            )
        return (
            f"与障碍物({name}, 顶面Z={top_z}m)发生干涉(净空仅{round(dist*1000, 1)}mm)。"
            f"请分两步正交越障：第一步保持当前X、Y不变，原地垂直抬升至Z={round(top_z + 0.12, 3)}m；"
            f"第二步保持Z={round(top_z + 0.12, 3)}m不变水平移动到目标托盘上方，最后再垂直下降释放。"
        )

    def execute_move(self, target_xyz: list, enable_sim_guard: bool = True, steps: int = 240) -> dict:
        down_orn = p.getQuaternionFromEuler([math.pi, 0, 0])
        ll = [p.getJointInfo(self.robot_id, j)[8] for j in range(7)]
        ul = [p.getJointInfo(self.robot_id, j)[9] for j in range(7)]
        jr = [ul[j] - ll[j] for j in range(7)]
        rp = [0.0, 0.3, 0.0, -1.2, 0.0, 1.0, 0.0]
        target_joints = p.calculateInverseKinematics(
            self.robot_id, 6, target_xyz, down_orn,
            lowerLimits=ll, upperLimits=ul, jointRanges=jr, restPoses=rp,
            maxNumIterations=200, residualThreshold=1e-5
        )

        for j in range(7):
            if ll[j] < ul[j] and not (ll[j] - 0.02 <= target_joints[j] <= ul[j] + 0.02):
                return {
                    "status": "rejected",
                    "reason": f"关节 {j} 超出物理限位，目标点超出机械臂可达工作空间。请将坐标限制在安全工作空间 X∈[0.35, 0.62], Y∈[-0.32, 0.32], Z∈[0.02, 0.34] 内，且越障时先原地垂直抬升 Z 轴再水平移动。",
                    "current_ee_pos": self.get_ee_pos(),
                }

        if enable_sim_guard:
            state_id = p.saveState()
            start_joints = [p.getJointState(self.robot_id, j)[0] for j in range(7)]
            for s in range(1, steps + 1, 5):
                alpha = s / steps
                interp = [start_joints[j] + alpha * (target_joints[j] - start_joints[j]) for j in range(7)]
                for j in range(7):
                    p.resetJointState(self.robot_id, j, interp[j])
                if self.grasped:
                    ee = self.get_ee_pos()
                    p.resetBasePositionAndOrientation(self.cube_id, [ee[0], ee[1], ee[2] - 0.04], [0, 0, 0, 1])
                safe, advice = self._diagnose_3d_clearance()
                if not safe:
                    p.restoreState(state_id)
                    p.removeState(state_id)
                    self.episode_stats["collisions_prevented"] += 1
                    return {
                        "status": "collision_intercepted",
                        "reason": advice,
                        "current_ee_pos": self.get_ee_pos(),
                    }
            p.restoreState(state_id)
            p.removeState(state_id)

        start_joints = [p.getJointState(self.robot_id, j)[0] for j in range(7)]
        for s in range(1, steps + 1):
            if self.dynamic_intruder and not self.intruder_spawned and s == steps // 2 and self.grasped:
                ee_now = self.get_ee_pos()
                intruder_pos = [
                    round((ee_now[0] + target_xyz[0]) / 2.0, 3),
                    round((ee_now[1] + target_xyz[1]) / 2.0, 3),
                    round(ee_now[2], 3),
                ]
                self._add_box("dynamic_intruder", intruder_pos, [0.03, 0.03, 0.04], [0.95, 0.1, 0.1, 0.95])
                self.intruder_spawned = True
                self.episode_stats["estops_triggered"] += 1
                self._capture_frame()
                return {
                    "status": "emergency_stop_preempted",
                    "reason": f"移动至 50% 进度时突发动态障碍物闯入坐标 {intruder_pos}，已触发底层急停！请基于当前悬停坐标重新规划避让路径。",
                    "current_ee_pos": ee_now,
                }

            alpha = s / steps
            interp = [start_joints[j] + alpha * (target_joints[j] - start_joints[j]) for j in range(7)]
            for j in range(7):
                p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL, targetPosition=interp[j], force=500, positionGain=0.15)
            p.stepSimulation()
            if s % 24 == 0:
                self._capture_frame()

        for _ in range(30):
            p.stepSimulation()
        return {"status": "executed", "current_ee_pos": self.get_ee_pos()}

    def execute_grasp(self) -> dict:
        if self.grasped:
            return {"status": "already_grasped"}
        ee = self.get_ee_pos()
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube_id)
        dist = math.dist(ee, cube_pos)
        if dist > 0.065:
            return {
                "status": "grasp_failed",
                "reason": f"末端距离物块中心 {round(dist*100, 1)}cm（需 <6.5cm）。若受远距感知噪声影响，请先移动到观测坐标上方校准近景视觉伺服后再抓取。",
                "ee_pos": ee,
            }
        self.constraint_id = p.createConstraint(
            self.robot_id, 6, self.cube_id, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, -0.04], [0, 0, 0]
        )
        self.grasped = True
        self._capture_frame()
        return {"status": "grasped", "ee_pos": ee}

    def execute_release(self) -> dict:
        if not self.grasped:
            return {"status": "not_grasped"}
        p.removeConstraint(self.constraint_id)
        self.constraint_id = None
        self.grasped = False
        for _ in range(100):
            p.stepSimulation()
        self._capture_frame()
        success = self._check_success()
        return {
            "status": "released",
            "task_completed": success,
            "cube_final_pos": [round(float(v), 4) for v in p.getBasePositionAndOrientation(self.cube_id)[0]],
        }


SIM = EmbodiedSimEnv()


class ResetInput(BaseModel):
    seed: int = Field(42, description="随机场景种子")
    difficulty: str = Field("medium", description="场景拓扑难度: easy / medium / hard / overhang")
    enable_noise: bool = Field(True, description="是否开启传感器高斯观测噪声")
    dynamic_intruder: bool = Field(False, description="是否开启移动中途动态障碍物急停")
    record: bool = Field(False, description="是否录制仿真帧")


class MoveInput(BaseModel):
    x: float = Field(..., description="目标末端 X 坐标 (m)")
    y: float = Field(..., description="目标末端 Y 坐标 (m)")
    z: float = Field(..., description="目标末端 Z 坐标 (m)")
    enable_sim_guard: bool = Field(True, description="是否开启仿真在环物理推演校验")


@mcp.tool()
def reset_environment(params: ResetInput) -> str:
    """重置桌面抓取仿真环境并返回初始传感器观测状态"""
    obs = SIM.reset(
        seed=params.seed,
        difficulty=params.difficulty,
        enable_noise=params.enable_noise,
        dynamic_intruder=params.dynamic_intruder,
        record=params.record,
    )
    return json.dumps(obs, ensure_ascii=False)


@mcp.tool()
def get_scene_state() -> str:
    """获取机械臂末端及周围环境的最新传感器观测状态（接近目标时自动切换近景高精度视觉伺服）"""
    return json.dumps(SIM.get_observation(), ensure_ascii=False)


@mcp.tool()
def move_to(params: MoveInput) -> str:
    """控制机械臂末端平滑移动至指定三维坐标，开启物理护栏时会在执行前进行虚拟轨迹碰撞校验"""
    res = SIM.execute_move([params.x, params.y, params.z], enable_sim_guard=params.enable_sim_guard)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def grasp_object() -> str:
    """闭合末端夹爪抓取目标物块"""
    return json.dumps(SIM.execute_grasp(), ensure_ascii=False)


@mcp.tool()
def release_object() -> str:
    """张开末端夹爪释放目标物块并判定任务是否成功"""
    return json.dumps(SIM.execute_release(), ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
