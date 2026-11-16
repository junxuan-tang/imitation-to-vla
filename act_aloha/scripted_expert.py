# Adapted from scripted_policy.py in ACT (https://github.com/tonyzhaozh/act).
# Original code: MIT License, Copyright (c) 2023 Tony Z. Zhao. Full text: licenses/ACT_LICENSE
"""
脚本专家（递方块任务），移植自 ACT 原版仓库 scripted_policy.py。

和原版的区别：
  1. 删掉了对 ACT 仓库 constants / ee_sim_env / IPython / matplotlib 的 import，只需要 numpy 和 pyquaternion。
  2. 左手交接高度抬高 2.5 cm（LEFT_MEET_DZ）。原版左手在 meet_xyz 下方 2 cm 接方块；在我们的 MuJoCo 3.8.1 里，
     右手夹着的方块比原版高 2~3 cm，左手张开的上面那根手指正好撞在方块侧面，一路把方块推出右手，
     方块掉回桌上（左手手指先碰到方块，奖励在第 ~208 步就到了 4，所以按奖励判定看起来全部成功）。
     抬高 2.5 cm 后 100/100 条真正交接成功，第一次奖励到 4 的中位数是第 290 步，和 HF 上的脚本数据一致。
  插值逻辑和右手轨迹一字未改。

输入：每一步环境返回的 TimeStep（ts）。第 0 步只用它来规划轨迹。
输出：16 维动作 = [左手 xyz(3), 左手四元数(4), 左夹爪(1), 右手 xyz(3), 右手四元数(4), 右夹爪(1)]
      夹爪：1 张开，0 合上。这个动作只能给「末端执行器环境」用。
"""
import numpy as np
from pyquaternion import Quaternion


class BasePolicy:
    def __init__(self, inject_noise=False):
        self.inject_noise = inject_noise
        self.step_count = 0
        self.left_trajectory = None
        self.right_trajectory = None

    def generate_trajectory(self, ts_first):
        raise NotImplementedError  # 子类必须自己实现

    @staticmethod
    def interpolate(curr_waypoint, next_waypoint, t):
        """在两个关键点之间按时间比例做线性插值。"""
        t_frac = (t - curr_waypoint["t"]) / (next_waypoint["t"] - curr_waypoint["t"])
        curr_xyz, curr_quat, curr_grip = curr_waypoint["xyz"], curr_waypoint["quat"], curr_waypoint["gripper"]
        next_xyz, next_quat, next_grip = next_waypoint["xyz"], next_waypoint["quat"], next_waypoint["gripper"]
        xyz = curr_xyz + (next_xyz - curr_xyz) * t_frac
        quat = curr_quat + (next_quat - curr_quat) * t_frac  # 注意：逐分量插值且没归一化，不是 slerp
        gripper = curr_grip + (next_grip - curr_grip) * t_frac
        return xyz, quat, gripper

    def __call__(self, ts):
        # 第 0 步规划整条轨迹，之后开环执行（不再看观测）
        if self.step_count == 0:
            self.generate_trajectory(ts)

        # 到了某个关键点的时刻，就把它取出来作为「当前关键点」
        if self.left_trajectory[0]["t"] == self.step_count:
            self.curr_left_waypoint = self.left_trajectory.pop(0)
        next_left_waypoint = self.left_trajectory[0]

        if self.right_trajectory[0]["t"] == self.step_count:
            self.curr_right_waypoint = self.right_trajectory.pop(0)
        next_right_waypoint = self.right_trajectory[0]

        left_xyz, left_quat, left_gripper = self.interpolate(
            self.curr_left_waypoint, next_left_waypoint, self.step_count)
        right_xyz, right_quat, right_gripper = self.interpolate(
            self.curr_right_waypoint, next_right_waypoint, self.step_count)

        if self.inject_noise:  # 给位置加 ±1 厘米的均匀噪声，默认关闭
            scale = 0.01
            left_xyz = left_xyz + np.random.uniform(-scale, scale, left_xyz.shape)
            right_xyz = right_xyz + np.random.uniform(-scale, scale, right_xyz.shape)

        action_left = np.concatenate([left_xyz, left_quat, [left_gripper]])
        action_right = np.concatenate([right_xyz, right_quat, [right_gripper]])

        self.step_count += 1
        return np.concatenate([action_left, action_right])


class PickAndTransferPolicy(BasePolicy):
    LEFT_MEET_DZ = 0.025   # 左手交接高度相对原版抬高多少（米），原因见文件开头

    def generate_trajectory(self, ts_first):
        init_mocap_pose_right = ts_first.observation["mocap_pose_right"]
        init_mocap_pose_left = ts_first.observation["mocap_pose_left"]

        box_info = np.array(ts_first.observation["env_state"])
        box_xyz = box_info[:3]  # 特权信息：方块的精确位置

        gripper_pick_quat = Quaternion(init_mocap_pose_right[3:])
        gripper_pick_quat = gripper_pick_quat * Quaternion(axis=[0.0, 1.0, 0.0], degrees=-60)

        meet_left_quat = Quaternion(axis=[1.0, 0.0, 0.0], degrees=90)
        meet_xyz = np.array([0, 0.5, 0.25])
        left_dz = -0.02 + self.LEFT_MEET_DZ   # 原版是 -0.02

        self.left_trajectory = [
            {"t": 0, "xyz": init_mocap_pose_left[:3], "quat": init_mocap_pose_left[3:], "gripper": 0},  # sleep
            {"t": 100, "xyz": meet_xyz + np.array([-0.1, 0, left_dz]), "quat": meet_left_quat.elements, "gripper": 1},  # approach meet position
            {"t": 260, "xyz": meet_xyz + np.array([0.02, 0, left_dz]), "quat": meet_left_quat.elements, "gripper": 1},  # move to meet position
            {"t": 310, "xyz": meet_xyz + np.array([0.02, 0, left_dz]), "quat": meet_left_quat.elements, "gripper": 0},  # close gripper
            {"t": 360, "xyz": meet_xyz + np.array([-0.1, 0, left_dz]), "quat": np.array([1, 0, 0, 0]), "gripper": 0},  # move left
            {"t": 400, "xyz": meet_xyz + np.array([-0.1, 0, left_dz]), "quat": np.array([1, 0, 0, 0]), "gripper": 0},  # stay
        ]

        self.right_trajectory = [
            {"t": 0, "xyz": init_mocap_pose_right[:3], "quat": init_mocap_pose_right[3:], "gripper": 0},  # sleep
            {"t": 90, "xyz": box_xyz + np.array([0, 0, 0.08]), "quat": gripper_pick_quat.elements, "gripper": 1},  # approach the cube
            {"t": 130, "xyz": box_xyz + np.array([0, 0, -0.015]), "quat": gripper_pick_quat.elements, "gripper": 1},  # go down
            {"t": 170, "xyz": box_xyz + np.array([0, 0, -0.015]), "quat": gripper_pick_quat.elements, "gripper": 0},  # close gripper
            {"t": 200, "xyz": meet_xyz + np.array([0.05, 0, 0]), "quat": gripper_pick_quat.elements, "gripper": 0},  # approach meet position
            {"t": 220, "xyz": meet_xyz, "quat": gripper_pick_quat.elements, "gripper": 0},  # move to meet position
            {"t": 310, "xyz": meet_xyz, "quat": gripper_pick_quat.elements, "gripper": 1},  # open gripper
            {"t": 360, "xyz": meet_xyz + np.array([0.1, 0, 0]), "quat": gripper_pick_quat.elements, "gripper": 1},  # move to right
            {"t": 400, "xyz": meet_xyz + np.array([0.1, 0, 0]), "quat": gripper_pick_quat.elements, "gripper": 1},  # stay
        ]
