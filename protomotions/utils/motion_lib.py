import os
from copy import deepcopy
from typing import Any, Tuple
from easydict import EasyDict
import sys
sys.path.insert(0, '/home/lsf_storage/dataset/workspace/ProtoMotions/poselib/poselib/core')
import rotation3d
import importlib
importlib.reload(rotation3d)  # 强制重载
import numpy as np
import torch
import yaml
from lightning_fabric.utilities.rank_zero import _get_rank
from torch import Tensor, nn

from isaac_utils import rotations, torch_utils
from protomotions.simulator.base_simulator.config import RobotConfig
from protomotions.simulator.base_simulator.robot_state import RobotState
from protomotions.utils.device_dtype_mixin import DeviceDtypeModuleMixin
from poselib.core.rotation3d import quat_angle_axis, quat_inverse, quat_mul_norm
from poselib.skeleton.skeleton3d import SkeletonMotion, SkeletonState, SkeletonTree

# CT hack: remap phys_anim to protomotions for backwards compatibility of pre-existing motion files
import sys
import protomotions

sys.modules['phys_anim'] = protomotions

# 集成代码1中的必要部分：FLD模型、robot_config、生成逻辑
import torch.nn as nn
import numpy as np  # 用于np.pi和cumsum
from dataclasses import dataclass, field
from typing import List, Optional, Dict

# state_idx_dict (obs_dim=38)
state_idx_dict = {
    "base_lin_vel": [0, 1, 2],
    "base_ang_vel": [3, 4, 5],
    "projected_gravity": [6, 7, 8],
    "dof_pos_leg_l": [9, 10, 11, 12, 13, 14],  # 6
    "dof_pos_leg_r": [15, 16, 17, 18, 19, 20],  # 6
    "dof_pos_waist": [21, 22, 23],             # 3
    "dof_pos_arm_l": [24, 25, 26, 27, 28, 29, 30],  # 7
    "dof_pos_arm_r": [31, 32, 33, 34, 35, 36, 37],  # 7
}

@dataclass
class ConfigBuilder:
    pass

@dataclass
class InitState:
    pos: List[float]
    default_joint_angles: Dict[str, float]

@dataclass
class ControlConfig:
    control_type: str
    use_biased_controller: bool
    map_actions_to_pd_range: bool
    stiffness: Dict[str, float]
    damping: Dict[str, float]

@dataclass
class RobotAssetConfig:
    collapse_fixed_joints: bool
    replace_cylinder_with_capsule: bool
    flip_visual_attachments: bool
    armature: float
    thickness: float
    max_angular_velocity: float
    max_linear_velocity: float
    density: float
    angular_damping: float
    linear_damping: float
    asset_file_name: str
    usd_asset_file_name: str
    robot_type: str
    self_collisions: bool
    default_dof_drive_mode: int

@dataclass
class RobotConfig(ConfigBuilder):
    body_names: List[str]
    dof_names: List[str]
    dof_body_ids: List[int]
    dof_obs_size: int
    joint_axis: List[str]
    number_of_actions: int
    self_obs_max_coords_size: int
    left_foot_name: str
    right_foot_name: str
    head_body_name: str
    
    asset: RobotAssetConfig
    
    dof_offsets: Optional[List[int]] = None
    num_bodies: Optional[int] = None
    num_dof: Optional[int] = None
    num_key_bodies: Optional[int] = None
    contact_bodies: Optional[List[str]] = None
    trackable_bodies_subset: Optional[List[str]] = None
    self_obs_size: Optional[int] = None
    
    dof_effort_limits: Optional[List[float]] = None
    dof_vel_limits: Optional[List[float]] = None
    dof_armatures: Optional[List[float]] = None
    dof_joint_frictions: Optional[List[float]] = None
    key_bodies: Optional[List[str]] = None
    non_termination_contact_bodies: Optional[List[str]] = None
    init_state: Optional[InitState] = None
    mimic_small_marker_bodies: Optional[List[str]] = None
    
    contact_pairs_multiplier: int = 16
    control: ControlConfig = field(default_factory=lambda: ControlConfig(control_type='proportional', use_biased_controller=False, map_actions_to_pd_range=True, stiffness={}, damping={}))

    def __post_init__(self):
        if self.num_bodies is None:
            self.num_bodies = len(self.body_names)
        if self.contact_bodies is None:
            self.contact_bodies = self.body_names.copy()
        if self.trackable_bodies_subset is None:
            self.trackable_bodies_subset = self.body_names.copy()
        if self.self_obs_size is None:
            self.self_obs_size = self.self_obs_max_coords_size
        if self.num_key_bodies is None and self.key_bodies is not None:
            self.num_key_bodies = len(self.key_bodies)
        if self.dof_offsets is None:
            self.dof_offsets = self._compute_dof_offsets(self.joint_axis)
        if self.num_dof is None:
            self.num_dof = self.dof_offsets[-1]

    def _compute_dof_offsets(self, joint_axis: List[str]) -> List[int]:
        dof_offsets: List[int] = [0]
        dofs_so_far = 0
        for axis in joint_axis:
            if axis == 'free':
                dofs_so_far += 6
            else:
                dofs_so_far += len(axis)
            dof_offsets.append(dofs_so_far)
        return dof_offsets

# 实例化 robot_config (完全匹配 YAML)
robot_config = RobotConfig(
    body_names=['pelvis', 'head', 'left_hip_pitch_link', 'left_hip_roll_link', 'left_hip_yaw_link', 'left_knee_link', 'left_ankle_pitch_link', 'left_ankle_roll_link', 'right_hip_pitch_link', 'right_hip_roll_link', 'right_hip_yaw_link', 'right_knee_link', 'right_ankle_pitch_link', 'right_ankle_roll_link', 'waist_yaw_link', 'waist_roll_link', 'torso_link', 'left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_shoulder_yaw_link', 'left_elbow_link', 'left_wrist_roll_link', 'left_wrist_pitch_link', 'left_wrist_yaw_link', 'left_rubber_hand', 'right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_shoulder_yaw_link', 'right_elbow_link', 'right_wrist_roll_link', 'right_wrist_pitch_link', 'right_wrist_yaw_link', 'right_rubber_hand'],
    dof_names=['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint'],
    dof_body_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
    dof_obs_size=174,  # 29 * 6
    joint_axis=['y', 'x', 'z', 'y', 'y', 'x', 'y', 'x', 'z', 'y', 'y', 'x', 'z', 'x', 'y', 'y', 'x', 'z', 'y', 'x', 'y', 'z', 'y', 'x', 'z', 'y', 'x', 'y', 'z'],
    number_of_actions=29,
    self_obs_max_coords_size=493,
    left_foot_name="left_ankle_pitch_link",
    right_foot_name="right_ankle_pitch_link",
    head_body_name="head",
    asset=RobotAssetConfig(
        collapse_fixed_joints=False,
        replace_cylinder_with_capsule=True,
        flip_visual_attachments=False,
        armature=0.001,
        thickness=0.01,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        density=0.001,
        angular_damping=0.0,
        linear_damping=0.0,
        asset_file_name="urdf/g1.urdf",
        usd_asset_file_name="usd/g1/g1.usd",
        robot_type="g1",
        self_collisions=False,
        default_dof_drive_mode=3
    ),
    dof_effort_limits=[88.0, 88.0, 88.0, 139.0, 50.0, 50.0, 88.0, 88.0, 88.0, 139.0, 50.0, 50.0, 88.0, 50.0, 50.0, 25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0, 25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0],
    dof_vel_limits=[32.0, 32.0, 32.0, 20.0, 37.0, 37.0, 32.0, 32.0, 32.0, 20.0, 37.0, 37.0, 32.0, 37.0, 37.0, 37.0, 37.0, 37.0, 37.0, 37.0, 22.0, 22.0, 37.0, 37.0, 37.0, 37.0, 37.0, 22.0, 22.0],
    dof_armatures=[0.03] * 29,
    dof_joint_frictions=[0.03] * 29,
    key_bodies=["left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_pitch_link", "right_ankle_pitch_link"],
    non_termination_contact_bodies=["left_wrist_yaw_link", "left_wrist_pitch_link", "left_wrist_roll_link", "right_wrist_yaw_link", "right_wrist_pitch_link", "right_wrist_roll_link", "left_ankle_pitch_link", "left_ankle_roll_link", "right_ankle_pitch_link", "right_ankle_roll_link"],
    init_state=InitState(
        pos=[0.0, 0.0, 0.8],
        default_joint_angles={
            'left_hip_pitch_joint': -0.1,
            'left_hip_roll_joint': 0.0,
            'left_hip_yaw_joint': 0.0,
            'left_knee_joint': 0.3,
            'left_ankle_pitch_joint': -0.2,
            'left_ankle_roll_joint': 0.0,
            'right_hip_pitch_joint': -0.1,
            'right_hip_roll_joint': 0.0,
            'right_hip_yaw_joint': 0.0,
            'right_knee_joint': 0.3,
            'right_ankle_pitch_joint': -0.2,
            'right_ankle_roll_joint': 0.0,
            'waist_yaw_joint': 0.0,
            'waist_roll_joint': 0.0,
            'waist_pitch_joint': 0.0,
            'left_shoulder_pitch_joint': 0.0,
            'left_shoulder_roll_joint': 0.0,
            'left_shoulder_yaw_joint': 0.0,
            'left_elbow_joint': 0.0,
            'left_wrist_roll_joint': 0.0,
            'left_wrist_pitch_joint': 0.0,
            'left_wrist_yaw_joint': 0.0,
            'right_shoulder_pitch_joint': 0.0,
            'right_shoulder_roll_joint': 0.0,
            'right_shoulder_yaw_joint': 0.0,
            'right_elbow_joint': 0.0,
            'right_wrist_roll_joint': 0.0,
            'right_wrist_pitch_joint': 0.0,
            'right_wrist_yaw_joint': 0.0
        }
    ),
    trackable_bodies_subset=['pelvis', 'head', 'left_ankle_link', 'right_ankle_link', 'left_rubber_hand', 'right_rubber_hand'],
    control=ControlConfig(
        control_type="proportional",
        use_biased_controller=False,
        map_actions_to_pd_range=True,
        stiffness={
            'hip_yaw': 100,
            'hip_roll': 100,
            'hip_pitch': 100,
            'knee': 200,
            'ankle_pitch': 20,
            'ankle_roll': 20,
            'waist_yaw': 400,
            'waist_roll': 400,
            'waist_pitch': 400,
            'shoulder_pitch': 90,
            'shoulder_roll': 60,
            'shoulder_yaw': 20,
            'elbow': 60,
            'wrist_roll': 4.0,
            'wrist_pitch': 4.0,
            'wrist_yaw': 4.0
        },
        damping={
            'hip_yaw': 2.5,
            'hip_roll': 2.5,
            'hip_pitch': 2.5,
            'knee': 5.0,
            'ankle_pitch': 0.2,
            'ankle_roll': 0.1,
            'waist_yaw': 5.0,
            'waist_roll': 5.0,
            'waist_pitch': 5.0,
            'shoulder_pitch': 2.0,
            'shoulder_roll': 1.0,
            'shoulder_yaw': 0.4,
            'elbow': 1.0,
            'wrist_roll': 0.2,
            'wrist_pitch': 0.2,
            'wrist_yaw': 0.2
        }
    )
)

# pure torch quat_from_angle_axis (w_last=True, [x y z w])
def quat_from_angle_axis(angle_axis, device=None):
    if device is None:
        device = angle_axis.device
    angle = torch.norm(angle_axis, dim=-1, keepdim=True)
    axis = angle_axis / (angle + 1e-8)
    sin = torch.sin(angle / 2)
    cos = torch.cos(angle / 2)
    quat = torch.cat((axis * sin, cos), dim=-1).to(device)  # [x y z w]
    return quat

# 四元数转exp_map (angle_axis)
def quat_to_exp_map(quat, device=None):
    if device is None:
        device = quat.device
    w = quat[..., 3]
    xyz = quat[..., :3]
    theta = 2 * torch.acos(torch.clamp(w, -1.0, 1.0))
    theta = theta % (2 * np.pi)
    theta[theta > np.pi] -= 2 * np.pi
    norm_xyz = torch.norm(xyz, dim=-1, keepdim=True)
    axis = xyz / (norm_xyz + 1e-8)
    exp_map = axis * theta.unsqueeze(-1)
    return exp_map.to(device)

# 四元数乘法函数 (q1 * q2, w_last)
def quat_multiply(q1, q2, device=None):
    if device is None:
        device = q1.device
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([x, y, z, w], dim=-1).to(device)

# 四元数共轭
def quat_conjugate(q, device=None):
    if device is None:
        device = q.device
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1).to(device)

quat_from_exp_map = quat_from_angle_axis

class FLD(nn.Module):
    def __init__(self,
                 observation_dim,
                 observation_horizon,
                 latent_channel,
                 device,
                 dt=0.02,
                 encoder_shape=None,
                 decoder_shape=None,
                 **kwargs,
                 ):
        if kwargs:
            print("FLD.__init__ got unexpected arguments, which will be ignored: "
                  + str([key for key in kwargs.keys()]))
        super(FLD, self).__init__()
        self.input_channel = observation_dim
        self.observation_horizon = observation_horizon
        self.latent_channel = latent_channel
        self.device = device
        self.dt = dt
        self.args = torch.linspace(-(observation_horizon - 1) * self.dt / 2, (observation_horizon - 1) * self.dt / 2, self.observation_horizon, dtype=torch.float, device=self.device)
        self.freqs = torch.fft.rfftfreq(observation_horizon, device=self.device)[1:] * observation_horizon
        self.encoder_shape = encoder_shape if encoder_shape is not None else [int(self.input_channel / 3)]
        self.decoder_shape = decoder_shape if decoder_shape is not None else [int(self.input_channel / 3)]

        
        encoder_layers = []
        curr_in_channel = self.input_channel
        for hidden_channel in self.encoder_shape:
            encoder_layers.append(
                nn.Conv1d(
                    curr_in_channel,
                    hidden_channel,
                    observation_horizon,
                    stride=1,
                    padding=int((observation_horizon - 1) / 2),
                    dilation=1,
                    groups=1,
                    bias=True,
                    padding_mode='zeros')
                )
            encoder_layers.append(nn.BatchNorm1d(num_features=hidden_channel))
            encoder_layers.append(nn.ELU())
            curr_in_channel = hidden_channel
        encoder_layers.append(
            nn.Conv1d(
                self.encoder_shape[-1],
                latent_channel,
                observation_horizon,
                stride=1,
                padding=int((observation_horizon - 1) / 2),
                dilation=1,
                groups=1,
                bias=True,
                padding_mode='zeros')
            )
        encoder_layers.append(nn.BatchNorm1d(num_features=latent_channel))
        encoder_layers.append(nn.ELU())
        self.encoder = nn.Sequential(*encoder_layers).to(self.device)
        self.encoder.train()
        self.phase_encoder = nn.ModuleList()
        for _ in range(latent_channel):
            phase_encoder_layers = []
            phase_encoder_layers.append(nn.Linear(observation_horizon, 2))
            phase_encoder_layers.append(nn.BatchNorm1d(num_features=2))
            phase_encoder = nn.Sequential(*phase_encoder_layers).to(self.device)
            self.phase_encoder.append(phase_encoder)
        self.phase_encoder.train()
        decoder_layers = []
        curr_in_channel = latent_channel
        for hidden_channel in self.decoder_shape:
            decoder_layers.append(
                nn.Conv1d(
                    curr_in_channel,
                    hidden_channel,
                    observation_horizon,
                    stride=1,
                    padding=int((observation_horizon - 1) / 2),
                    dilation=1,
                    groups=1,
                    bias=True,
                    padding_mode='zeros')
                )
            decoder_layers.append(nn.BatchNorm1d(num_features=hidden_channel))
            decoder_layers.append(nn.ELU())
            curr_in_channel = hidden_channel
        decoder_layers.append(
            nn.Conv1d(
                self.decoder_shape[-1],
                self.input_channel,
                observation_horizon,
                stride=1,
                padding=int((observation_horizon - 1) / 2),
                dilation=1,
                groups=1,
                bias=True,
                padding_mode='zeros')
            )
        self.decoder = nn.Sequential(*decoder_layers).to(self.device)
        self.decoder.train()

    def forward(self, x, k=1):
        x = self.encoder(x)
        latent = x
        frequency, amplitude, offset = self.fft(x)
        phase = torch.zeros((x.size(0), self.latent_channel), device=self.device, dtype=torch.float)
        for i in range(self.latent_channel):
            phase_shift = self.phase_encoder[i](x[:, i, :])
            phase[:, i] = torch.atan2(phase_shift[:, 1], phase_shift[:, 0]) / (2 * torch.pi)
        
        params = [phase, frequency, amplitude, offset] # (batch_size, latent_channel)
        phase_dynamics = phase.unsqueeze(0) + frequency.unsqueeze(0) * self.dt * torch.arange(0, k, device=self.device, dtype=torch.float, requires_grad=False).view(-1, 1, 1) # (k, batch_size, latent_channel)
        z = amplitude.unsqueeze(-1).unsqueeze(0) * torch.sin(2 * torch.pi * ((frequency.unsqueeze(-1) * self.args).unsqueeze(0) + phase_dynamics.unsqueeze(-1))) + offset.unsqueeze(-1).unsqueeze(0) # (k, batch_size, latent_channel, observation_horizon)
        signal = z[0]
        pred_dynamics = self.decoder(z.flatten(0, 1)).view(k, -1, self.input_channel, self.observation_horizon) # (k, batch_size, input_channel, observation_horizon)
        # shapes: pred_dynamics [4,1900,27,51];latent [1900,8,51]; amplitude [1900,8];
        return pred_dynamics, latent, signal, params, z.clone().detach()
    
    def fft(self, x):
        rfft = torch.fft.rfft(x, dim=2)
        magnitude = rfft.abs()
        spectrum = magnitude[:, :, 1:]
        power = torch.square(spectrum)
        frequency = torch.sum(self.freqs * power, dim=2) / torch.sum(power, dim=2)
        amplitude = 2 * torch.sqrt(torch.sum(power, dim=2)) / self.observation_horizon
        offset = rfft.real[:, :, 0] / self.observation_horizon
        return frequency, amplitude, offset

    def get_dynamics_error(self, state_transitions, k):
        self.eval()
        state_transitions_sequence = torch.zeros(
            state_transitions.size(0),
            state_transitions.size(1) - self.observation_horizon + 1,
            self.observation_horizon,
            state_transitions.size(2),
            dtype=torch.float,
            device=self.device,
            requires_grad=False
            )# shape [10,190,51,27]
        for step in range(state_transitions.size(1) - self.observation_horizon + 1):
            state_transitions_sequence[:, step] = state_transitions[:, step:step + self.observation_horizon, :]
        with torch.no_grad():
            pred_dynamics, _, _, _, _ = self.forward(state_transitions_sequence.flatten(0, 1).swapaxes(1, 2), k)
        pred_dynamics = pred_dynamics.swapaxes(2, 3).view(k, -1, state_transitions.size(1) - self.observation_horizon + 1, self.observation_horizon, state_transitions.size(2))
        error = torch.zeros(state_transitions.size(0), device=self.device, dtype=torch.float, requires_grad=False)
        for i in range(k):
            error[:] += torch.square((pred_dynamics[i, :, :state_transitions_sequence.size(1) - i] - state_transitions_sequence[:, i:])).mean(dim=(1, 2, 3))
        return error

# dof_to_local_rotation (调整为 yaml 配置: 29 actuated joints, bodies=33, offsets from 0, j=0 to 28 for actuated, remaining unit quat)
def dof_to_local_rotation(dof_pos, robot_config, num_bodies, base_quat, device=None):
    if device is None:
        device = dof_pos.device
    H = dof_pos.shape[0]
    bodies = robot_config.dof_body_ids  # [1 to 29]
    dof_offsets = robot_config.dof_offsets  # [0,1,2,...,29]
    local_rot = torch.zeros(H, num_bodies, 4, device=device)  # [H, num_bodies, 4]
    local_rot[:, :, -1] = 1.0  # w=1
    
    # 设置浮动基座旋转 (body_id=0)
    local_rot[:, 0] = base_quat.to(device)
    
    # 处理致动关节 (j=0 to 28, body_id=1 to 29)
    for j in range(len(bodies)):
        body_id = bodies[j]
        joint_offset = dof_offsets[j]
        joint_size = dof_offsets[j + 1] - dof_offsets[j]
        joint_axis = robot_config.joint_axis[j]
        
        if joint_size == 1:
            theta = dof_pos[:, joint_offset].unsqueeze(-1)  # [H, 1]
            angle_axis = torch.zeros(H, 3, device=device)
            axis_idx = {'x': 0, 'y': 1, 'z': 2}[joint_axis]
            angle_axis[:, axis_idx] = theta.squeeze(-1)
            quat = quat_from_angle_axis(angle_axis, device=device)
            local_rot[:, body_id] = quat.to(device)
        elif joint_size == 3:
            exp_map = dof_pos[:, joint_offset:joint_offset+3]  # [H, 3]
            quat = quat_from_exp_map(exp_map, device=device)
            local_rot[:, body_id] = quat.to(device)
        else:
            raise ValueError("Unsupported joint size")
    
    # 剩余身体 (if num_bodies > 30, e.g., 31 or 33, 保持单位 quat
    return local_rot.to(device)


# 生成动态motion的函数（仿照代码1，但不保存npy，直接返回SkeletonMotion列表）
def generate_fld_motions(weights_path, statistics_path, mjcf_path, device, H=1000, fps=30.0, latent_channel=8, obs_dim=38, horizon=51, num_motions=1):
    motions = []
    skeleton_trees = []
    
    # 加载 FLD 权重和 statistics
    fld = FLD(obs_dim, horizon, latent_channel, device, encoder_shape=[64,64], decoder_shape=[64,64])
    loaded_dict = torch.load(weights_path, map_location=device, weights_only=True)
    fld.load_state_dict(loaded_dict['fld_state_dict'])
    fld.eval()
    
    statistics = torch.load(statistics_path, map_location=device, weights_only=True)
    mean = statistics["state_transitions_mean"].to(device)
    std = statistics["state_transitions_std"].to(device)
    
    # 加载 skeleton_tree，使用 MJCF
    skeleton_tree = SkeletonTree.from_mjcf(mjcf_path)
    num_loaded_bodies = len(skeleton_tree.node_names)

    # 添加修复，只移动存在的属性
    skeleton_tree._local_translation = skeleton_tree._local_translation.to(device)
    if hasattr(skeleton_tree, '_local_rotation'):
        skeleton_tree._local_rotation = skeleton_tree._local_rotation.to(device)


    
    for _ in range(num_motions):  # 生成多个motions
        # 生成 decoded_seq
        dt = 1.0 / fps
        latent_encoding = torch.randn(1, latent_channel, 4, device=device)  # [1, latent_channel, 4]
        decoded_seq = []
        center_idx = horizon // 2
        for t in range(H):
            latent_encoding[0, :, 0] += latent_encoding[0, :, 1] * dt
            latent_encoding[0, :, 0] = (latent_encoding[0, :, 0] + 0.5) % 1.0 - 0.5
            
            phase = latent_encoding[0, :, 0]
            frequency = latent_encoding[0, :, 1]
            amplitude = latent_encoding[0, :, 2]
            offset = latent_encoding[0, :, 3]
            
            reconstructed_z = amplitude.unsqueeze(-1) * torch.sin(2 * np.pi * (frequency.unsqueeze(-1) * fld.args + phase.unsqueeze(-1))) + offset.unsqueeze(-1)
            reconstructed_z = reconstructed_z.unsqueeze(0)  # [1, latent_channel, horizon]
            
            with torch.no_grad():
                decoded_obs_pred = fld.decoder(reconstructed_z)  # [1, obs_dim, horizon]
                decoded_obs_raw = decoded_obs_pred.permute(0, 2, 1)[:, center_idx, :]  # [1, obs_dim]
                decoded_obs = decoded_obs_raw * std + mean  # 去归一化
            decoded_seq.append(decoded_obs.squeeze(0))
        
        decoded_seq = torch.stack(decoded_seq).to(device)  # [H, 38]
        
        # 转换
        lin_vel_idx = state_idx_dict["base_lin_vel"]
        lin_vel = decoded_seq[:, lin_vel_idx]  # [H, 3]
        root_trans = torch.cumsum(lin_vel * dt, dim=0)  # [H, 3]  # 移除多余 .to(device)
        
        ang_vel_idx = state_idx_dict["base_ang_vel"]
        base_ang_vel = decoded_seq[:, ang_vel_idx]  # [H, 3]
        
        base_quat = torch.zeros(H, 4, device=device)
        base_quat[0, -1] = 1.0
        for t in range(1, H):
            delta_aa = base_ang_vel[t-1] * dt
            delta_q = quat_from_angle_axis(delta_aa, device=device)
            base_quat[t] = quat_multiply(base_quat[t-1], delta_q, device=device)
        base_quat = base_quat / torch.norm(base_quat, dim=-1, keepdim=True)
        
        dof_pos_idx = list(range(9, 38))
        actuated_dof_pos = decoded_seq[:, dof_pos_idx]  # [H, 29]
        
        # 计算 dof_vels [H, 29] from actuated_dof_pos
        dof_vels = torch.zeros_like(actuated_dof_pos)
        if H > 1:
            dof_vels[1:] = (actuated_dof_pos[1:] - actuated_dof_pos[:-1]) / dt
            dof_vels[0] = dof_vels[1]  # pad first with second
        
        # 计算 local_rot [H, num_loaded_bodies, 4] (基于加载的 31)
        local_rot = dof_to_local_rotation(actuated_dof_pos, robot_config, num_loaded_bodies, base_quat, device=device)
        
        # 构建 SkeletonMotion (基于 31)
        sk_state = SkeletonState.from_rotation_and_root_translation(
            skeleton_tree,
            local_rot, 
            root_trans, 
            is_local=True
        )
        print(local_rot.device, root_trans.device)  # 确认cuda
        if local_rot.device.type == 'cpu':
            local_rot = local_rot.to(device)
        if root_trans.device.type == 'cpu':
            root_trans = root_trans.to(device)
        sk_motion = SkeletonMotion.from_skeleton_state(sk_state, fps=fps)
        
        # 计算 global_angular_velocity [H, num_loaded_bodies, 3]
        global_angular_velocity = torch.zeros(H, num_loaded_bodies, 3, device=device)
        if H > 1:
            for t in range(H-1):
                dq = quat_multiply(sk_motion.global_rotation[t+1], quat_conjugate(sk_motion.global_rotation[t], device=device), device=device)
                theta = 2 * torch.acos(torch.clamp(dq[..., 3], -1.0, 1.0)).unsqueeze(-1)
                axis = dq[..., :3] / (torch.sin(theta / 2) + 1e-8)
                global_angular_velocity[t] = axis * theta / dt
            global_angular_velocity[-1] = global_angular_velocity[-2]  # pad last
        
        # 计算 global_velocity [H, num_loaded_bodies, 3]
        global_velocity = torch.zeros(H, num_loaded_bodies, 3, device=device)
        if H > 1:
            global_velocity[1:] = (sk_motion.global_translation[1:] - sk_motion.global_translation[:-1]) / dt
            global_velocity[0] = global_velocity[1]  # pad first with second
        
        # 更新 sk_motion 的属性 (velocity等)
        sk_motion._global_velocity = global_velocity
        sk_motion._global_angular_velocity = global_angular_velocity
        sk_motion._global_root_velocity = lin_vel
        sk_motion._global_root_angular_velocity = base_ang_vel
        sk_motion.dof_vels = dof_vels
        sk_motion.dof_pos = actuated_dof_pos 
        # sk_motion.skeleton_tree = skeleton_tree  # 确保skeleton_tree附加

    
        # 添加扩展 SkeletonTree 到33 bodies
        body_names = robot_config.body_names  # 33
        node_names = skeleton_tree.node_names[:]  # copy list 31
        parent_indices = skeleton_tree.parent_indices.clone().to(device)  # 添加 .to(device)
        tree_local_translation = skeleton_tree.local_translation.clone().to(device)  # 添加 .to(device)

        missing = [name for name in body_names if name not in node_names]
        parent_map = {
            'left_rubber_hand': 'left_wrist_yaw_link',
            'right_rubber_hand': 'right_wrist_yaw_link',
        }

        for m in missing:
            if m in parent_map:
                p = parent_map[m]
                p_i = node_names.index(p)
                node_names.append(m)
                parent_indices = torch.cat([parent_indices, torch.tensor([p_i], device=device)])
                tree_local_translation = torch.cat([tree_local_translation, torch.zeros(1, 3, device=device)])
            else:
                print(f"No parent for {m}")

        new_skeleton_tree = SkeletonTree(node_names, parent_indices, tree_local_translation)

        # 扩展 local_rot 到33 [H, 33, 4]
        extended_local_rot = torch.zeros(H, len(body_names), 4, device=device)
        extended_local_rot[:, :, 3] = 1.0  # unit quat

        for i, name in enumerate(skeleton_tree.node_names):
            j = body_names.index(name)
            extended_local_rot[:, j, :] = local_rot[:, i, :]

        for m in missing:
            if m in parent_map:
                p = parent_map[m]
                p_j = body_names.index(p)
                j = body_names.index(m)
                extended_local_rot[:, j, :] = extended_local_rot[:, p_j, :]  

        # Use extended local_rot for sk_state
        sk_state = SkeletonState.from_rotation_and_root_translation(
            new_skeleton_tree,
            extended_local_rot, 
            root_trans, 
            is_local=True
        )
        sk_motion = SkeletonMotion.from_skeleton_state(sk_state, fps=fps)

        # 计算 global_angular_velocity [H, 33, 3]
        global_angular_velocity = torch.zeros(H, len(body_names), 3, device=device)
        if H > 1:
            for t in range(H-1):
                dq = quat_multiply(sk_motion.global_rotation[t+1], quat_conjugate(sk_motion.global_rotation[t], device=device), device=device)
                theta = 2 * torch.acos(torch.clamp(dq[..., 3], -1.0, 1.0)).unsqueeze(-1)
                axis = dq[..., :3] / (torch.sin(theta / 2) + 1e-8)
                global_angular_velocity[t] = axis * theta / dt
            global_angular_velocity[-1] = global_angular_velocity[-2]

        # 计算 global_velocity [H, 33, 3]
        global_velocity = torch.zeros(H, len(body_names), 3, device=device)
        if H > 1:
            global_velocity[1:] = (sk_motion.global_translation[1:] - sk_motion.global_translation[:-1]) / dt
            global_velocity[0] = global_velocity[1]

        # 更新 sk_motion 的属性 (velocity等)
        sk_motion._global_velocity = global_velocity
        sk_motion._global_angular_velocity = global_angular_velocity
        sk_motion._global_root_velocity = lin_vel
        sk_motion._global_root_angular_velocity = base_ang_vel
        sk_motion.dof_vels = dof_vels
        sk_motion.dof_pos = actuated_dof_pos  

        motions.append(sk_motion)
        skeleton_trees.append(new_skeleton_tree)

        return motions, skeleton_trees

class LoadedMotions(nn.Module):
    def __init__(
            self,
            motions: Tuple[SkeletonMotion],
            motion_lengths: Tensor,
            motion_weights: Tensor,
            motion_fps: Tensor,
            motion_dt: Tensor,
            motion_num_frames: Tensor,
            motion_files: Tuple[str],
            ref_respawn_offsets: Tensor,
            text_embeddings: Tensor = None,
            has_text_embeddings: Tensor = None,
            **kwargs,  # Catch some nn.Module arguments that aren't needed
    ):
        super().__init__()
        self.motions = motions
        self.motion_files = motion_files
        self.register_buffer("motion_lengths", motion_lengths, persistent=False)
        self.register_buffer("motion_weights", motion_weights, persistent=False)
        self.register_buffer("motion_fps", motion_fps, persistent=False)
        self.register_buffer("motion_dt", motion_dt, persistent=False)
        self.register_buffer("motion_num_frames", motion_num_frames, persistent=False)
        self.register_buffer(
            "ref_respawn_offsets", ref_respawn_offsets, persistent=False
        )
        if text_embeddings is None:
            text_embeddings = torch.zeros(len(motions), 3, 512, dtype=torch.float32)
            has_text_embeddings = torch.zeros(len(motions), dtype=torch.bool)
        self.register_buffer("text_embeddings", text_embeddings, persistent=False)
        self.register_buffer(
            "has_text_embeddings", has_text_embeddings, persistent=False
        )


class MotionLib(DeviceDtypeModuleMixin):
    gts: Tensor
    grs: Tensor
    lrs: Tensor
    gvs: Tensor
    gavs: Tensor
    grvs: Tensor
    gravs: Tensor
    dvs: Tensor
    length_starts: Tensor
    motion_ids: Tensor
    key_body_ids: Tensor

    def __init__(
        self,
        motion_file,
        robot_config: RobotConfig,
        key_body_ids,
        device="cpu",
        ref_height_adjust: float = 0,
        target_frame_rate: int = 30,
        create_text_embeddings: bool = False,
        fix_motion_heights: bool = True,
        skeleton_tree: Any = None,
        local_rot_conversion: Tensor = None,
        w_last: bool = True,
        H: int = 1000,  # 新增: 生成参数
        fps: float = 30.0,
        latent_channel: int = 8,
        obs_dim: int = 38,
        horizon: int = 51,
        num_motions: int = 1,  # 生成motions数量
        real_time_mode: bool = False,  # 新增: 实时模式标志
        dt: float = 0.02,  # 新增: 时间步 (从 kwargs 或 cfg 获取)
        num_envs: int = 1024,  # 新增: 环境数量
    ):
        super().__init__()
        self.w_last = w_last
        self.fix_heights = fix_motion_heights
        self.skeleton_tree = skeleton_tree
        self.create_text_embeddings = create_text_embeddings
        self.robot_config = robot_config
        self.ref_height_adjust = ref_height_adjust
        self.local_rot_conversion = local_rot_conversion
        self.real_time_mode = real_time_mode
        self.dt = dt
        self.num_envs = num_envs  # 新增: 环境数量
        # 新增: 保存所有新参数到 self
        self.latent_channel = latent_channel  # 关键: 保存 latent_channel
        self.obs_dim = obs_dim
        self.horizon = horizon
        self.H = H
        self.fps = fps
        self.num_motions = num_motions  # 如果需要

        # 移到这里：公共初始化 key_body_ids（从传入参数生成 tensor）
        key_body_ids_tensor = torch.tensor(key_body_ids, dtype=torch.long, device=device)
        self.register_buffer("key_body_ids", key_body_ids_tensor, persistent=False)

        # 修改: 添加实时模式下的初始化逻辑
        print(f"实时模式 enabled: {self.real_time_mode}")
        if self.real_time_mode:
            print("实时模式 enabled: True")
            print("实时加载!!!")

            # 新增: 在实时模式下加载 skeleton_tree（使用 generate_fld_motions 中的硬编码 MJCF 路径）
            mjcf_path = "/home/dataset/workspace/ProtoMotions/protomotions/data/assets/mjcf/g1.xml"  # 如需调整路径，修改
            self.skeleton_tree = SkeletonTree.from_mjcf(mjcf_path)
            
            # 新增: 扩展 SkeletonTree 到33 bodies (如 generate_fld_motions)
            body_names = self.robot_config.body_names
            node_names = self.skeleton_tree.node_names[:]
            parent_indices = self.skeleton_tree.parent_indices.clone()
            tree_local_translation = self.skeleton_tree._local_translation.clone()
            missing = [name for name in body_names if name not in node_names]
            parent_map = {
                'left_rubber_hand': 'left_wrist_yaw_link',
                'right_rubber_hand': 'right_wrist_yaw_link',
            }
            for m in missing:
                if m in parent_map:
                    p = parent_map[m]
                    p_i = node_names.index(p)
                    node_names.append(m)
                    parent_indices = torch.cat([parent_indices, torch.tensor([p_i])])
                    tree_local_translation = torch.cat([tree_local_translation, torch.zeros(1, 3)])
            self.skeleton_tree = SkeletonTree(node_names, parent_indices, tree_local_translation)
            
            # 新增: 初始化 FLD 和实时缓冲 (batch = num_envs)
            self.fld = FLD(self.obs_dim, self.horizon, self.latent_channel, device, dt=self.dt, encoder_shape=[64,64], decoder_shape=[64,64])
            if motion_file.endswith('.pt'):
                loaded_dict = torch.load(motion_file, map_location=device, weights_only=True)
                self.fld.load_state_dict(loaded_dict['fld_state_dict'])
                statistics_path = os.path.join(os.path.dirname(motion_file), 'statistics.pt')
                statistics = torch.load(statistics_path, map_location=device, weights_only=True)
                self.state_transitions_mean = statistics["state_transitions_mean"].to(device)
                self.state_transitions_std = statistics["state_transitions_std"].to(device)
            self.fld_observation_buf = torch.zeros(num_envs, horizon, obs_dim, device=device)
            self.latent_encoding = torch.zeros(num_envs, latent_channel, 4, device=device)
            self.decoded_obs = torch.zeros(num_envs, obs_dim, device=device)
            self._sample_latent_encoding()  # 这里调用，现在 self.latent_channel 已定义            
            # 修改: 创建 dummy self.state 以兼容项目代码 (重复 dummy 为 num_envs "motions")
            dummy_tree = SkeletonTree(
                node_names=["dummy"],  # len=1
                parent_indices=torch.tensor([-1], device=device),  # len=1，使用传入的 device
                local_translation=torch.zeros(1, 3, device=device)  # len=1
            )  
            
            dummy_local_rot = torch.zeros(2, dummy_tree.num_joints, 4, device=device)  # [2, 1, 4]
            dummy_local_rot[:, :, 3] = 1.0
            dummy_root_trans = torch.zeros(2, 3, device=device)  # [2, 3]
            
            dummy_sk_state = SkeletonState.from_rotation_and_root_translation(
                dummy_tree,
                dummy_local_rot,
                dummy_root_trans,
                is_local=True
            )
            
            dummy_motion = SkeletonMotion.from_skeleton_state(
                dummy_sk_state,
                fps=1/self.dt
            )
            dummy_motion.dof_pos = torch.zeros(2, self.robot_config.num_dof, device=device)
            dummy_motion.dof_vels = torch.zeros(2, self.robot_config.num_dof, device=device)
            dummy_motion._global_velocity = torch.zeros(2, dummy_tree.num_joints, 3, device=device)
            dummy_motion._global_angular_velocity = torch.zeros(2, dummy_tree.num_joints, 3, device=device)
            dummy_motion._global_root_velocity = torch.zeros(2, 3, device=device)
            dummy_motion._global_root_angular_velocity = torch.zeros(2, 3, device=device)

            self.state = LoadedMotions(
                motions=(dummy_motion,) * num_envs,  # 重复 num_envs 次
                motion_lengths=torch.tensor([self.dt] * num_envs, device=device, dtype=torch.float32),  
                motion_weights=torch.tensor([1.0 / num_envs] * num_envs, device=device, dtype=torch.float32),
                motion_fps=torch.tensor([1/self.dt] * num_envs, device=device, dtype=torch.float32),
                motion_dt=torch.tensor([self.dt] * num_envs, device=device, dtype=torch.float32),
                motion_num_frames=torch.tensor([2] * num_envs, device=device, dtype=torch.int64),  
                motion_files=("",) * num_envs,  
                ref_respawn_offsets=torch.tensor([0.0] * num_envs, device=device, dtype=torch.float32),
                text_embeddings=torch.zeros(num_envs, 3, 512, dtype=torch.float32, device=device),
                has_text_embeddings=torch.tensor([False] * num_envs, dtype=torch.bool, device=device)
            )
            # 原因: 项目 cat [m.dof_pos for m in motions] 假设非空，用 dummy motion (零值/1帧) 填充缓冲，避免 RuntimeError，而不影响实时生成
        else:
            # 原加载逻辑保持不变
            if motion_file.endswith('.pt'):
                print("Treating motion_file as FLD weights_path.")
                weights_path = motion_file
                weights_dir = os.path.dirname(motion_file)
                statistics_path = os.path.join(weights_dir, 'statistics.pt')
                if not os.path.exists(statistics_path):
                    raise FileNotFoundError(f"Statistics file not found at {statistics_path}")
                mjcf_path = "/home/dataset/workspace/ProtoMotions/protomotions/data/assets/mjcf/g1.xml"  # 硬编码mjcf_path
                motions, skeleton_trees = generate_fld_motions(
                    weights_path, statistics_path, mjcf_path, device, H, fps, latent_channel, obs_dim, horizon, num_motions
                )
                self._load_from_generated_motions(motions, fps, device, target_frame_rate, skeleton_trees)
                key_body_ids_tensor = torch.tensor(
                    [self.skeleton_trees[0].index(name) for name in robot_config.key_bodies],
                    dtype=torch.long, device=device
                )
            elif str(motion_file).split(".")[-1] in ["yaml", "npy", "npz", "np"]:
                print("Loading motions from yaml/npy file")
                self._load_motions(motion_file, target_frame_rate)
                key_body_ids_tensor = torch.tensor(key_body_ids, dtype=torch.long, device=device)
            else:
                rank = _get_rank()
                if rank is None:
                    rank = 0
                motion_file = motion_file.replace("_slurmrank", f"_{rank}")
                print(f"Loading motions from state file: {motion_file}")

                with open(motion_file, "rb") as file:
                    state: LoadedMotions = torch.load(file, map_location="cpu")

                state_dict = {
                    **vars(state),
                    **{k: v for k, v in state._buffers.items() if v is not None},
                }
                self.state = LoadedMotions(**state_dict)
                key_body_ids_tensor = torch.tensor(key_body_ids, dtype=torch.long, device=device)

        self.motion_file = motion_file

        # 修改: 只在非实时模式下注册这些缓冲，因为实时模式不使用静态motions
        if not self.real_time_mode:
            motions = self.state.motions
            self.register_buffer(
                "gts",
                torch.cat([m.global_translation for m in motions], dim=0).to(
                    dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "grs",
                torch.cat([m.global_rotation for m in motions], dim=0).to(
                    dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "lrs",
                torch.cat([m.local_rotation for m in motions], dim=0).to(
                    dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "grvs",
                torch.cat([m.global_root_velocity for m in motions], dim=0).to(
                    dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "gravs",
                torch.cat([m.global_root_angular_velocity for m in motions], dim=0).to(
                    dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "gavs",
                torch.cat([m.global_angular_velocity for m in motions], dim=0).to(
                    dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "gvs",
                torch.cat([m.global_velocity for m in motions], dim=0).to(
                    dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "dvs",
                torch.cat([m.dof_vels for m in motions], dim=0).to(
                    device=device, dtype=torch.float32
                ),
                persistent=False,
            )

            lengths = self.state.motion_num_frames
            lengths_shifted = lengths.roll(1)
            lengths_shifted[0] = 0
            self.register_buffer(
                "length_starts", lengths_shifted.cumsum(0), persistent=False
            )

            self.register_buffer(
                "motion_ids",
                torch.arange(
                    len(self.state.motions), dtype=torch.long, device=self._device
                ),
                persistent=False,
            )

            # Register key_body_ids as a buffer
            self.register_buffer("key_body_ids", key_body_ids_tensor, persistent=False)

        self.to(device)
        
        # 新增: 在 self.to(device) 后迁移 skeleton_tree（如果实时模式）
        if self.real_time_mode:
            # 手动迁移所有内部 Tensor 属性到 device
            self.skeleton_tree._parent_indices = self.skeleton_tree._parent_indices.to(self.device)
            self.skeleton_tree._local_translation = self.skeleton_tree._local_translation.to(self.device)
            
            # 强制初始化 _local_rotation 如果为 None，到 device 上（避免 property 在 cpu 创建）
            if not hasattr(self.skeleton_tree, '_local_rotation') or self.skeleton_tree._local_rotation is None:
                dtype = self.skeleton_tree._local_translation.dtype
                self.skeleton_tree._local_rotation = torch.zeros((self.skeleton_tree.num_joints, 4), dtype=dtype, device=self.device)
                self.skeleton_tree._local_rotation[..., 3] = 1.0  # 单位四元数
            
            else:
                self.skeleton_tree._local_rotation = self.skeleton_tree._local_rotation.to(self.device)
            
            # 可选: 打印确认迁移（应为 cuda:0 cuda:0 cuda:0）
            print("SkeletonTree devices after migration:", 
                  self.skeleton_tree._parent_indices.device, 
                  self.skeleton_tree._local_translation.device, 
                  self.skeleton_tree._local_rotation.device if hasattr(self.skeleton_tree, '_local_rotation') else 'None')

    def _load_from_generated_motions(self, motions, fps, device, target_frame_rate, skeleton_trees=None):
        motion_lengths = []
        motion_weights = []
        motion_fpses = []
        motion_dt = []
        motion_num_frames = []
        motion_files = ["generated"] * len(motions)  # 虚拟文件
        ref_respawn_offsets = [0] * len(motions)
        text_embeddings = None
        has_text_embeddings = None

        for motion in motions:
            curr_dt = 1.0 / fps
            num_frames = motion.global_translation.shape[0]
            curr_len = curr_dt * (num_frames - 1)
            motion_lengths.append(curr_len)
            motion_num_frames.append(num_frames)
            motion_dt.append(curr_dt)
            motion_fpses.append(fps)
            
            curr_dof_vels = self._compute_motion_dof_vels(motion)
            motion.dof_vels = curr_dof_vels.to(device)
            motion_weights.append(1.0 / len(motions))  # 均匀权重

        motion_lengths = torch.tensor(motion_lengths, device=device, dtype=torch.float32)

        motion_weights = torch.tensor(
            motion_weights, dtype=torch.float32, device=device
        )

        ref_respawn_offsets = torch.tensor(
            ref_respawn_offsets, dtype=torch.float32, device=device
        )

        motion_fpses = torch.tensor(
            motion_fpses, device=device, dtype=torch.float32
        )
        motion_dt = torch.tensor(motion_dt, device=device, dtype=torch.float32)
        motion_num_frames = torch.tensor(motion_num_frames, device=device)

        self.state = LoadedMotions(
            motions=tuple(motions),
            motion_lengths=motion_lengths,
            motion_weights=motion_weights,
            motion_fps=motion_fpses,
            motion_dt=motion_dt,
            motion_num_frames=motion_num_frames,
            motion_files=tuple(motion_files),
            ref_respawn_offsets=ref_respawn_offsets,
            text_embeddings=text_embeddings,
            has_text_embeddings=has_text_embeddings,
        )
        # 添加这行保存 skeleton_trees（如果不为 None）
        if skeleton_trees is not None:
            self.skeleton_trees = skeleton_trees

    def num_motions(self):
        """Returns the number of motions in the state.

        Returns:
            int: The number of motions.
        """
        if self.real_time_mode:
            return self.num_envs
        else:
            return len(self.state.motions)

    def get_total_length(self):
        """Returns the total length of all motions.

        Returns:
            int: The total length of all motions.
        """
        return sum(self.state.motion_lengths)

    def get_motion(self, motion_id):
        return self.state.motions[motion_id]

    def sample_motions(self, n, valid_mask=None):
        if valid_mask is not None:
            weights = self.state.motion_weights.clone()
            weights[~valid_mask] = 0
        else:
            weights = self.state.motion_weights

        motion_ids = torch.multinomial(weights, num_samples=n, replacement=True)

        return motion_ids

    def sample_text_embeddings(self, motion_ids: Tensor) -> Tensor:
        """Samples text embeddings for the given motion IDs.

        Args:
            motion_ids (Tensor): A tensor containing the IDs of the motions.

        Returns:
            Tensor: A tensor containing the sampled text embeddings for the given motion IDs.
        """
        if hasattr(self.state, "text_embeddings"):
            indices = torch.randint(0, 3, (motion_ids.shape[0],), device=self.device)
            return self.state.text_embeddings[motion_ids, indices]
        return 0

    def sample_time(self, motion_ids, truncate_time=None):
        phase = torch.rand(motion_ids.shape, device=self.device)

        motion_len = self.state.motion_lengths[motion_ids]

        if truncate_time is not None:
            assert truncate_time >= 0.0
            motion_len -= truncate_time
            assert torch.all(motion_len >= 0)

        motion_time = phase * motion_len
        return motion_time

    def get_motion_length(self, motion_ids):
        if motion_ids is None:
            return self.state.motion_lengths
        else:
            return self.state.motion_lengths[motion_ids]

    # 修改: get_motion_state 方法添加实时模式支持 (原有逻辑保持，但添加 if 分支)
    def get_motion_state(
            self, motion_ids, motion_times, joint_3d_format="exp_map"
    ) -> RobotState:
        if self.real_time_mode:
            # 新增: 实时模式下，从 decoded_obs 生成参考 motion state
            # 假设已调用 update_fld 更新 decoded_obs
            batch = motion_ids.shape[0]
            
            # 修复: 先选行，再选列
            selected_obs = self.decoded_obs[motion_ids]  # [batch, obs_dim]
            
            lin_vel_idx = state_idx_dict["base_lin_vel"]
            lin_vel = selected_obs[:, lin_vel_idx]  # [batch, 3]
            
            ang_vel_idx = state_idx_dict["base_ang_vel"]
            ang_vel = selected_obs[:, ang_vel_idx]  # [batch, 3]
            
            projected_gravity = selected_obs[:, state_idx_dict["projected_gravity"]]  # [batch, 3]，未使用，但可填充
            
            actuated_dof_pos = selected_obs[:, 9:38]  # [batch, 29]
            
            # 计算 root_trans (实时单步)
            root_trans = lin_vel * self.dt  # [batch, 3]
            
            # 计算 base_quat
            base_quat = torch.zeros(batch, 4, device=self.device)
            base_quat[:, -1] = 1.0
            # 实时中假设单步，积分 ang_vel (简化，实际可维护状态)
            delta_aa = ang_vel * self.dt
            delta_q = quat_from_angle_axis(delta_aa, device=self.device)
            base_quat = quat_multiply(base_quat, delta_q, device=self.device)
            
            # 计算 dof_vels 从 actuated_dof_pos (实时中可从环境获取或差分)
            dof_vels = torch.zeros_like(actuated_dof_pos)  # 简化，实际从环境dof_vel
            
            # 计算 local_rot [batch, num_bodies, 4]
            local_rot = dof_to_local_rotation(actuated_dof_pos, self.robot_config, self.robot_config.num_bodies, base_quat, self.device)
            
            # 构建 sk_state
            sk_state = SkeletonState.from_rotation_and_root_translation(
                self.skeleton_tree,
                local_rot,
                root_trans,
                is_local=True
            )
            
            # 替换原来的手动构建：用 from_skeleton_state 创建 sk_motion
            with torch.no_grad():
                sk_motion = SkeletonMotion.from_skeleton_state(
                    sk_state,
                    fps=1 / self.dt  # 用 1/dt 作为 fps
                )
            
            # 然后设置其他属性
            sk_motion._global_velocity = torch.zeros_like(sk_state.global_translation)
            sk_motion._global_angular_velocity = torch.zeros_like(sk_state.global_rotation[..., :3])
            sk_motion._global_root_velocity = lin_vel
            sk_motion._global_root_angular_velocity = ang_vel
            sk_motion.dof_vels = dof_vels
            sk_motion.dof_pos = actuated_dof_pos
                        
            return RobotState(
                root_pos=root_trans,
                root_rot=base_quat,
                root_vel=lin_vel,
                root_ang_vel=ang_vel,
                key_body_pos=sk_state.global_translation[:, self.key_body_ids],
                dof_pos=actuated_dof_pos,
                dof_vel=dof_vels,
                rigid_body_pos=sk_state.global_translation,
                rigid_body_rot=sk_state.global_rotation,
                rigid_body_vel=sk_motion._global_velocity,
                rigid_body_ang_vel=sk_motion._global_angular_velocity,
            )
        
        # 原有非实时逻辑保持不变
        motion_len = self.state.motion_lengths[motion_ids]
        motion_times = motion_times.clip(min=0).clip(
            max=motion_len
        )  # Making sure time is in bounds

        num_frames = self.state.motion_num_frames[motion_ids]
        dt = self.state.motion_dt[motion_ids]

        frame_idx0, frame_idx1, blend = self._calc_frame_blend(
            motion_times, motion_len, num_frames, dt
        )

        f0l = frame_idx0 + self.length_starts[motion_ids]
        f1l = frame_idx1 + self.length_starts[motion_ids]

        root_pos0 = self.gts[f0l, 0]
        root_pos1 = self.gts[f1l, 0]

        root_rot0 = self.grs[f0l, 0]
        root_rot1 = self.grs[f1l, 0]

        local_rot0 = self.lrs[f0l]
        local_rot1 = self.lrs[f1l]

        root_vel0 = self.grvs[f0l]
        root_vel1 = self.grvs[f1l]

        root_ang_vel0 = self.gravs[f0l]
        root_ang_vel1 = self.gravs[f1l]

        global_vel0 = self.gvs[f0l]
        global_vel1 = self.gvs[f1l]

        global_ang_vel0 = self.gavs[f0l]
        global_ang_vel1 = self.gavs[f1l]

        key_body_pos0 = self.gts[f0l.unsqueeze(-1), self.key_body_ids.unsqueeze(0)]
        key_body_pos1 = self.gts[f1l.unsqueeze(-1), self.key_body_ids.unsqueeze(0)]

        dof_vel0 = self.dvs[f0l]
        dof_vel1 = self.dvs[f1l]

        rigid_body_pos0 = self.gts[f0l]
        rigid_body_pos1 = self.gts[f1l]

        rigid_body_rot0 = self.grs[f0l]
        rigid_body_rot1 = self.grs[f1l]

        vals = [
            root_pos0,
            root_pos1,
            local_rot0,
            local_rot1,
            root_vel0,
            root_vel1,
            root_ang_vel0,
            root_ang_vel1,
            global_vel0,
            global_vel1,
            global_ang_vel0,
            global_ang_vel1,
            dof_vel0,
            dof_vel1,
            key_body_pos0,
            key_body_pos1,
            rigid_body_pos0,
            rigid_body_pos1,
            rigid_body_rot0,
            rigid_body_rot1,
        ]
        for v in vals:
            assert v.dtype != torch.float64

        blend = blend.unsqueeze(-1)

        root_pos: Tensor = (1.0 - blend) * root_pos0 + blend * root_pos1
        root_pos[:, 2] += self.ref_height_adjust

        root_rot: Tensor = torch_utils.slerp(root_rot0, root_rot1, blend)

        blend_exp = blend.unsqueeze(-1)
        key_body_pos = (1.0 - blend_exp) * key_body_pos0 + blend_exp * key_body_pos1
        key_body_pos[:, :, 2] += self.ref_height_adjust

        if hasattr(self, "dof_pos"):  # H1 joints
            dof_pos = (1.0 - blend) * self.dof_pos[f0l] + blend * self.dof_pos[f1l]
        else:
            local_rot = torch_utils.slerp(
                local_rot0, local_rot1, torch.unsqueeze(blend, axis=-1)
            )
            dof_pos: Tensor = self._local_rotation_to_dof(local_rot, joint_3d_format)

        root_vel = (1.0 - blend) * root_vel0 + blend * root_vel1
        root_ang_vel = (1.0 - blend) * root_ang_vel0 + blend * root_ang_vel1
        dof_vel = (1.0 - blend) * dof_vel0 + blend * dof_vel1
        rigid_body_pos = (1.0 - blend_exp) * rigid_body_pos0 + blend_exp * rigid_body_pos1
        rigid_body_pos[:, :, 2] += self.ref_height_adjust
        rigid_body_rot = torch_utils.slerp(rigid_body_rot0, rigid_body_rot1, blend_exp)
        global_vel = (1.0 - blend_exp) * global_vel0 + blend_exp * global_vel1
        global_ang_vel = (
            1.0 - blend_exp
        ) * global_ang_vel0 + blend_exp * global_ang_vel1

        motion_state = RobotState(
            root_pos=root_pos,
            root_rot=root_rot,
            root_vel=root_vel,
            root_ang_vel=root_ang_vel,
            key_body_pos=key_body_pos,
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            rigid_body_pos=rigid_body_pos,
            rigid_body_rot=rigid_body_rot,
            rigid_body_vel=global_vel,
            rigid_body_ang_vel=global_ang_vel,
        )

        return motion_state

    @staticmethod
    def _load_motion_file(motion_file):
        return SkeletonMotion.from_file(motion_file)

    @staticmethod
    def _slice_motion_file(motion, motion_timings):
        start, end = motion_timings
        start_frame = round(start * motion.fps)
        if end == -1:
            end_frame = motion.global_translation.shape[0]
        else:
            end_frame = int(end * motion.fps)

        assert (
                start_frame < end_frame
        ), f"Motion start frame {start_frame} >= motion end frame {end_frame}"

        sliced_local_rotation = motion.local_rotation[start_frame:end_frame].clone()
        sliced_root_translation = motion.root_translation[start_frame:end_frame].clone()

        new_sk_state = SkeletonState.from_rotation_and_root_translation(
            motion.skeleton_tree,
            sliced_local_rotation,
            sliced_root_translation,
            is_local=True,
        )
        sliced_motion = SkeletonMotion.from_skeleton_state(new_sk_state, fps=motion.fps)

        return sliced_motion

    def _load_motions(self, motion_file, target_frame_rate):
        if self.create_text_embeddings:
            from transformers import AutoTokenizer, XCLIPTextModel

            model = XCLIPTextModel.from_pretrained("microsoft/xclip-base-patch32")
            tokenizer = AutoTokenizer.from_pretrained("microsoft/xclip-base-patch32")

        motions = []
        motion_lengths = []
        motion_dt = []
        motion_num_frames = []
        text_embeddings = []
        has_text_embeddings = []
        motion_fpses = []
        (
            motion_files,
            motion_weights,
            motion_timings,
            full_motion_fpses,
            sub_motion_to_motion,
            ref_respawn_offsets,
            motion_labels,
        ) = self._fetch_motion_files(motion_file)

        num_sub_motions = len(sub_motion_to_motion)

        for f in range(num_sub_motions):
            motion_f = sub_motion_to_motion[f]
            curr_file = motion_files[motion_f]
            print(
                "Loading {:d}/{:d} motion files: {:s}".format(
                    f + 1, num_sub_motions, curr_file
                )
            )

            curr_motion = self._load_motion_file(curr_file)

            cur_fps = full_motion_fpses[motion_f]
            if cur_fps is None:
                cur_fps = curr_motion.fps
                
            if cur_fps > target_frame_rate:
                # Not necessary, but we downsample the FPS to save memory
                # do nothing if cur_fps <= target_frame_rate
                curr_motion = self._fix_motion_fps(
                    curr_motion,
                    cur_fps,
                    target_frame_rate,
                    self.skeleton_tree,
                )

            sub_motion = self._slice_motion_file(curr_motion, motion_timings[f])
            motion_fpses.append(float(sub_motion.fps))

            if self.fix_heights:
                sub_motion = self.fix_motion_heights(sub_motion, self.skeleton_tree)

            curr_dt = 1.0 / motion_fpses[f]

            num_frames = sub_motion.global_translation.shape[0]
            curr_len = 1.0 / motion_fpses[f] * (num_frames - 1)

            motion_dt.append(curr_dt)
            motion_num_frames.append(num_frames)

            curr_dof_vels = self._compute_motion_dof_vels(sub_motion)
            sub_motion.dof_vels = curr_dof_vels

            motions.append(sub_motion)
            motion_lengths.append(curr_len)

            if self.create_text_embeddings and motion_labels[f][0] != "":
                with torch.inference_mode():
                    inputs = tokenizer(
                        motion_labels[f],
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    )
                    outputs = model(**inputs)
                    pooled_output = outputs.pooler_output  # pooled (EOS token) states
                    text_embeddings.append(pooled_output)  # should be [3, 512]
                    has_text_embeddings.append(True)
            else:
                text_embeddings.append(
                    torch.zeros((3, 512), dtype=torch.float32)
                )  # just hold something temporary
                has_text_embeddings.append(False)

        motion_lengths = torch.tensor(
            motion_lengths, device=self._device, dtype=torch.float32
        )

        motion_weights = torch.tensor(
            motion_weights, dtype=torch.float32, device=self._device
        )
        motion_weights /= motion_weights.sum()

        ref_respawn_offsets = torch.tensor(
            ref_respawn_offsets, dtype=torch.float32, device=self._device
        )

        motion_fpses = torch.tensor(
            motion_fpses, device=self._device, dtype=torch.float32
        )
        motion_dt = torch.tensor(motion_dt, device=self._device, dtype=torch.float32)
        motion_num_frames = torch.tensor(motion_num_frames, device=self._device)

        text_embeddings = torch.stack(text_embeddings).detach().to(device=self._device)
        has_text_embeddings = torch.tensor(
            has_text_embeddings, dtype=torch.bool, device=self._device
        )

        self.state = LoadedMotions(
            motions=tuple(motions),
            motion_lengths=motion_lengths,
            motion_weights=motion_weights,
            motion_fps=motion_fpses,
            motion_dt=motion_dt,
            motion_num_frames=motion_num_frames,
            motion_files=tuple(motion_files),
            ref_respawn_offsets=ref_respawn_offsets,
            text_embeddings=text_embeddings,
            has_text_embeddings=has_text_embeddings,
        )

        num_motions = self.num_motions()
        total_len = self.get_total_length()

        print(
            "Loaded {:d} motions with a total length of {:.3f}s.".format(
                num_motions, total_len
            )
        )

    def _fetch_motion_files(self, motion_file):
        ext = os.path.splitext(motion_file)[1]
        if ext == ".yaml":
            dir_name = os.path.dirname(motion_file)
            motion_files = []
            sub_motion_to_motion = []
            ref_respawn_offsets = []
            motion_weights = []
            motion_timings = []
            motion_fpses = []
            motion_labels = []
            with open(os.path.join(os.getcwd(), motion_file), "r") as f:
                motion_config = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

            motion_list = sorted(
                motion_config.motions,
                key=lambda x: 1e6 if "idx" not in x else int(x.idx),
            )

            motion_index = 0

            for motion_id, motion_entry in enumerate(motion_list):
                curr_file = motion_entry.file
                curr_file = os.path.join(dir_name, curr_file)
                motion_files.append(curr_file)
                motion_fpses.append(motion_entry.get("fps", None))

                if "sub_motions" not in motion_entry:
                    motion_entry.sub_motions = [deepcopy(motion_entry)]
                    motion_entry.sub_motions[0].idx = motion_index

                for sub_motion in sorted(
                        motion_entry.sub_motions, key=lambda x: int(x.idx)
                ):
                    curr_weight = sub_motion.weight
                    assert curr_weight >= 0

                    assert motion_index == sub_motion.idx

                    motion_weights.append(curr_weight)

                    sub_motion_to_motion.append(motion_id)

                    ref_respawn_offset = sub_motion.get("ref_respawn_offset", 0)
                    ref_respawn_offsets.append(ref_respawn_offset)

                    if "timings" in sub_motion:
                        curr_timing = sub_motion.timings
                        start = curr_timing.start
                        end = curr_timing.end
                    else:
                        start = 0
                        end = -1

                    motion_timings.append([start, end])

                    sub_motion_labels = []
                    if "labels" in sub_motion:
                        # We assume 3 labels for each motion.
                        # If there are fewer than 3 labels, the last label is repeated to fill the list.
                        # If there are no labels, an empty string is used as the label.
                        for label in sub_motion.labels:
                            sub_motion_labels.append(label)
                            if len(sub_motion_labels) == 3:
                                break
                        if len(sub_motion_labels) == 0:
                            sub_motion_labels.append("")
                        while len(sub_motion_labels) < 3:
                            sub_motion_labels.append(sub_motion_labels[-1])
                    else:
                        sub_motion_labels.append("")
                        sub_motion_labels.append("")
                        sub_motion_labels.append("")

                    motion_labels.append(sub_motion_labels)

                    motion_index += 1
        else:
            motion_files = [motion_file]
            motion_weights = [1.0]
            motion_timings = [[0, -1]]
            motion_fpses = [None]
            sub_motion_to_motion = [0]
            ref_respawn_offsets = [0]
            motion_labels = [["", "", ""]]
        return (
            motion_files,
            motion_weights,
            motion_timings,
            motion_fpses,
            sub_motion_to_motion,
            ref_respawn_offsets,
            motion_labels,
        )

    def _calc_frame_blend(self, time, len, num_frames, dt):
        phase = time / len
        phase = torch.clip(phase, 0.0, 1.0)

        frame_idx0 = (phase * (num_frames - 1)).long()
        frame_idx1 = torch.min(frame_idx0 + 1, num_frames - 1)
        
        # 修改 clamp：统一 min/max 为 Tensor
        zero_tensor = torch.zeros_like(num_frames)
        max_tensor = num_frames - 1
        frame_idx0 = torch.clamp(frame_idx0, min=zero_tensor, max=max_tensor)
        frame_idx1 = torch.clamp(frame_idx1, min=zero_tensor, max=max_tensor)
        
        blend = (time - frame_idx0 * dt) / dt
        return frame_idx0, frame_idx1, blend

    def _compute_motion_dof_vels(self, motion: SkeletonMotion):
        num_frames = motion.global_translation.shape[0]
        dt = 1.0 / motion.fps
        dof_vels = []

        for f in range(num_frames - 1):
            local_rot0 = motion.local_rotation[f]
            local_rot1 = motion.local_rotation[f + 1]
            frame_dof_vel = self._local_rotation_to_dof_vel(local_rot0, local_rot1, dt)
            dof_vels.append(frame_dof_vel)

        dof_vels.append(dof_vels[-1])
        dof_vels = torch.stack(dof_vels, dim=0)

        return dof_vels

    # jp hack
    # get rid of this ASAP, need a proper way of projecting from max coords to reduced coords
    def _local_rotation_to_dof(self, local_rot, joint_3d_format):
        body_ids = self.robot_config.dof_body_ids
        dof_offsets = self.robot_config.dof_offsets

        n = local_rot.shape[0]
        dof_pos = torch.zeros((n, self.robot_config.num_dof), dtype=torch.float, device=self._device)

        for j in range(len(body_ids)):
            body_id = body_ids[j]
            joint_offset = dof_offsets[j]
            joint_size = dof_offsets[j + 1] - joint_offset

            if joint_size == 3:
                joint_q = local_rot[:, body_id]
                if joint_3d_format == "exp_map":
                    formatted_joint = torch_utils.quat_to_exp_map(joint_q, w_last=True)
                elif joint_3d_format == "xyz":
                    x, y, z = rotations.get_euler_xyz(joint_q, w_last=True)
                    formatted_joint = torch.stack([x, y, z], dim=-1)
                else:
                    raise ValueError(f"Unknown 3d format '{joint_3d_format}'")

                dof_pos[:, joint_offset: (joint_offset + joint_size)] = formatted_joint
            elif joint_size == 1:
                joint_q = local_rot[:, body_id]
                configured_joint_axis = self.robot_config.joint_axis[j]
                joint_theta, joint_axis = torch_utils.quat_to_angle_axis(
                    joint_q, w_last=True
                )
                if configured_joint_axis == "x":
                    joint_axis = joint_axis[..., 0]  # [batch]
                elif configured_joint_axis == "y":
                    joint_axis = joint_axis[..., 1]  # [batch]
                elif configured_joint_axis == "z":
                    joint_axis = joint_axis[..., 2]  # [batch]

                # 修复: 直接 [batch] * [batch]，不需要 expand to 3
                joint_theta = joint_theta * joint_axis  # [batch] * [batch] = [batch]

                joint_theta = rotations.normalize_angle(joint_theta)  # 直接 normalize [batch]，移除 [:, 1]

                dof_pos[:, joint_offset] = joint_theta

            else:
                print("Unsupported joint type")
                assert False

        return dof_pos

    def _local_rotation_to_dof_vel(self, local_rot0, local_rot1, dt):
        body_ids = self.robot_config.dof_body_ids
        dof_offsets = self.robot_config.dof_offsets

        dof_vel = torch.zeros([self.robot_config.num_dof], device=self._device)

        diff_quat_data = quat_mul_norm(quat_inverse(local_rot0), local_rot1)
        diff_angle, diff_axis = quat_angle_axis(diff_quat_data)
        local_vel = diff_axis * diff_angle.unsqueeze(-1) / dt
        local_vel = local_vel

        for j in range(len(body_ids)):
            body_id = body_ids[j]
            joint_offset = dof_offsets[j]
            joint_size = dof_offsets[j + 1] - joint_offset

            if joint_size == 3:
                joint_vel = local_vel[body_id]
                dof_vel[joint_offset: (joint_offset + joint_size)] = joint_vel

            elif joint_size == 1:
                assert joint_size == 1
                joint_vel = local_vel[body_id]
                dof_vel[joint_offset] = joint_vel[
                    1
                ]  # assume joint is always along y axis

            else:
                print("Unsupported joint type")
                assert False

        return dof_vel

    @staticmethod
    def fix_motion_heights(motion, skeleton_tree):
        if skeleton_tree is None:
            if hasattr(motion, "skeleton_tree"):
                skeleton_tree = motion.skeleton_tree
        body_heights = motion.global_translation[..., 2]
        min_height = body_heights.min()

        if skeleton_tree is None:
            motion.global_translation[..., 2] -= min_height
            return motion

        root_translation = motion.root_translation
        root_translation[:, 2] -= min_height

        new_sk_state = SkeletonState.from_rotation_and_root_translation(
            skeleton_tree,
            motion.global_rotation,
            root_translation,
            is_local=False,
        )

        new_motion = SkeletonMotion.from_skeleton_state(new_sk_state, fps=motion.fps)

        return new_motion

    @staticmethod
    def _fix_motion_fps(
            motion,
            orig_fps,
            target_frame_rate,
            skeleton_tree,
    ):
        if skeleton_tree is None:
            if hasattr(motion, "skeleton_tree"):
                skeleton_tree = motion.skeleton_tree
            else:
                return motion

        skip = int(np.round(orig_fps / target_frame_rate))

        lr = motion.local_rotation[::skip]
        rt = motion.root_translation[::skip]

        new_sk_state = SkeletonState.from_rotation_and_root_translation(
            skeleton_tree,
            lr,
            rt,
            is_local=True,
        )
        new_motion = SkeletonMotion.from_skeleton_state(new_sk_state, fps=target_frame_rate)

        return new_motion



    # 新增: 方法用于采样初始潜在编码 (实时模式)
    # def _sample_latent_encoding(self):
    #     self.latent_encoding[:, :, 0] = torch.rand(self.latent_encoding.shape[0], self.latent_encoding.shape[1], device=self.device) - 0.5  # phase
    #     self.latent_encoding[:, :, 1:] = torch.randn(self.latent_encoding.shape[0], self.latent_encoding.shape[1], 3, device=self.device)  # freq, amp, offset (可根据统计归一化)
    def _sample_latent_encoding(self):
            self.latent_encoding[:, :, 0] = torch.rand(self.num_envs, self.latent_channel, device=self.device) - 0.5
            self.latent_encoding[:, :, 1:] = torch.randn(self.num_envs, self.latent_channel, 3, device=self.device)
    # 新增: 方法用于每 physics step 更新 FLD 参数和解码观测 (实时模式)
    def update_fld(self, current_state):
        # current_state: [num_envs, obs_dim] 当前机器人状态 (e.g., base_lin_vel, ang_vel 等)
        # 更新观测缓冲
        self.fld_observation_buf[:, :-1] = self.fld_observation_buf[:, 1:]
        self.fld_observation_buf[:, -1] = current_state
        
        # Encoding
        standardized = (self.fld_observation_buf - self.state_transitions_mean) / self.state_transitions_std
        with torch.no_grad():
            _, _, _, params, _ = self.fld(standardized.swapaxes(1, 2))
        self.latent_encoding = torch.cat([p.unsqueeze(-1) for p in params], dim=-1)
        
        # 更新 phase
        self.latent_encoding[:, :, 0] += self.latent_encoding[:, :, 1] * self.dt
        self.latent_encoding[:, :, 0] = (self.latent_encoding[:, :, 0] + 0.5) % 1.0 - 0.5
        
        # 添加噪声 (可选，防止过拟合)
        self.latent_encoding[:, :, 1:] += torch.randn_like(self.latent_encoding[:, :, 1:]) * 0.01  # 小噪声水平，可调整
        
        # Decoding
        phase = self.latent_encoding[:, :, 0]
        freq = self.latent_encoding[:, :, 1]
        amp = self.latent_encoding[:, :, 2]
        offset = self.latent_encoding[:, :, 3]
        reconstructed_z = amp.unsqueeze(-1) * torch.sin(2 * np.pi * (freq.unsqueeze(-1) * self.fld.args + phase.unsqueeze(-1))) + offset.unsqueeze(-1)
        reconstructed_z = reconstructed_z.unsqueeze(0) if reconstructed_z.dim() == 2 else reconstructed_z  # 调整维度
        with torch.no_grad():
            decoded_obs_pred = self.fld.decoder(reconstructed_z)
        self.decoded_obs = decoded_obs_pred.swapaxes(1, 2)[:, -1] * self.state_transitions_std + self.state_transitions_mean  # 取最后一帧作为参考观测

