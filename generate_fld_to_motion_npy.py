import os
import torch
import numpy as np  # 新增: 用于np.pi和cumsum
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import torch.nn as nn
from poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState, SkeletonMotion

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
def quat_from_angle_axis(angle_axis):
    angle = torch.norm(angle_axis, dim=-1, keepdim=True)
    axis = angle_axis / (angle + 1e-8)
    sin = torch.sin(angle / 2)
    cos = torch.cos(angle / 2)
    quat = torch.cat((axis * sin, cos), dim=-1)  # [x y z w]
    return quat

# 四元数转exp_map (angle_axis)
def quat_to_exp_map(quat):
    w = quat[..., 3]
    xyz = quat[..., :3]
    theta = 2 * torch.acos(torch.clamp(w, -1.0, 1.0))
    theta = theta % (2 * np.pi)
    theta[theta > np.pi] -= 2 * np.pi
    norm_xyz = torch.norm(xyz, dim=-1, keepdim=True)
    axis = xyz / (norm_xyz + 1e-8)
    exp_map = axis * theta.unsqueeze(-1)
    return exp_map

# 四元数乘法函数 (q1 * q2, w_last)
def quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([x, y, z, w], dim=-1)

# 四元数共轭
def quat_conjugate(q):
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)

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
def dof_to_local_rotation(dof_pos, robot_config, num_bodies, base_quat):
    H = dof_pos.shape[0]
    bodies = robot_config.dof_body_ids  # [1 to 29]
    dof_offsets = robot_config.dof_offsets  # [0,1,2,...,29]
    local_rot = torch.zeros(H, num_bodies, 4, device=dof_pos.device)  # [H, num_bodies, 4]
    local_rot[:, :, -1] = 1.0  # w=1
    
    # 设置浮动基座旋转 (body_id=0)
    local_rot[:, 0] = base_quat
    
    # 处理致动关节 (j=0 to 28, body_id=1 to 29)
    for j in range(len(bodies)):
        body_id = bodies[j]
        joint_offset = dof_offsets[j]
        joint_size = dof_offsets[j + 1] - dof_offsets[j]
        joint_axis = robot_config.joint_axis[j]
        
        if joint_size == 1:
            theta = dof_pos[:, joint_offset].unsqueeze(-1)  # [H, 1]
            angle_axis = torch.zeros(H, 3, device=dof_pos.device)
            axis_idx = {'x': 0, 'y': 1, 'z': 2}[joint_axis]
            angle_axis[:, axis_idx] = theta.squeeze(-1)
            quat = quat_from_angle_axis(angle_axis)
            local_rot[:, body_id] = quat
        elif joint_size == 3:
            exp_map = dof_pos[:, joint_offset:joint_offset+3]  # [H, 3]
            quat = quat_from_exp_map(exp_map)
            local_rot[:, body_id] = quat
        else:
            raise ValueError("Unsupported joint size")
    
    # 剩余身体 (if num_bodies > 30, e.g., 31 or 33, 保持单位 quat
    return local_rot


# 主函数
def generate_fld_to_motion_npy(weights_path, statistics_path, mjcf_path, output_npy_path, H=1000, fps=30.0, latent_channel=8, obs_dim=38, horizon=51):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Step 1: 加载 FLD 权重和 statistics (不变)
    try:
        fld = FLD(obs_dim, horizon, latent_channel, device, encoder_shape=[64,64], decoder_shape=[64,64])
        loaded_dict = torch.load(weights_path, map_location=device, weights_only=True)
        fld.load_state_dict(loaded_dict['fld_state_dict'])
        fld.eval()
        
        statistics = torch.load(statistics_path, map_location=device, weights_only=True)
        mean = statistics["state_transitions_mean"]
        std = statistics["state_transitions_std"]
    except Exception as e:
        print(f"Error loading weights/statistics: {e}")
        return
    
    # Step 2: 加载 skeleton_tree，使用 MJCF（已知加载 31 bodies）
    try:
        print(f"Loading MJCF from: {mjcf_path}")
        skeleton_tree = SkeletonTree.from_mjcf(mjcf_path)
        if skeleton_tree is None:
            print(f"Failed to load MJCF file from: {mjcf_path}")
            return
        num_loaded_bodies = len(skeleton_tree.node_names)
        print(f"Skeleton has {num_loaded_bodies} bodies.")
        print("Loaded node_names:", skeleton_tree.node_names)  # 打印以验证
    except Exception as e:
        print(f"Error loading MJCF: {e}")
        return
    
    # Step 3: 生成 decoded_seq (不变)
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
        decoded_seq.append(decoded_obs.squeeze(0).cpu().numpy())
    
    decoded_seq = np.stack(decoded_seq)  # [H, 38]
    
    # Step 4: 转换 (不变)
    lin_vel_idx = state_idx_dict["base_lin_vel"]
    lin_vel = decoded_seq[:, lin_vel_idx]  # [H, 3]
    root_trans = np.cumsum(lin_vel * dt, axis=0)  # [H, 3]
    
    ang_vel_idx = state_idx_dict["base_ang_vel"]
    base_ang_vel = decoded_seq[:, ang_vel_idx]  # [H, 3]
    
    base_quat = torch.zeros(H, 4, device=device)
    base_quat[0, -1] = 1.0
    for t in range(1, H):
        delta_aa = torch.tensor(base_ang_vel[t-1], device=device) * dt
        delta_q = quat_from_angle_axis(delta_aa)
        base_quat[t] = quat_multiply(base_quat[t-1], delta_q)
    base_quat = base_quat / torch.norm(base_quat, dim=-1, keepdim=True)
    
    dof_pos_idx = list(range(9, 38))
    actuated_dof_pos = torch.tensor(decoded_seq[:, dof_pos_idx], device=device)  # [H, 29]
    
    # 计算 dof_vels [H, 29] from actuated_dof_pos
    dof_vels = torch.zeros_like(actuated_dof_pos)
    if H > 1:
        dof_vels[1:] = (actuated_dof_pos[1:] - actuated_dof_pos[:-1]) / dt
        dof_vels[0] = dof_vels[1]  # pad first with second
    
    # 计算 local_rot [H, num_loaded_bodies, 4] (基于加载的 31)
    local_rot = dof_to_local_rotation(actuated_dof_pos, robot_config, num_loaded_bodies, base_quat).cpu().numpy()
    
    # Step 5: 构建 SkeletonMotion (基于 31)
    try:
        sk_state = SkeletonState.from_rotation_and_root_translation(
            skeleton_tree,
            torch.tensor(local_rot), 
            torch.tensor(root_trans), 
            is_local=True
        )
        sk_motion = SkeletonMotion.from_skeleton_state(sk_state, fps=fps)
        print("sk_motion.global_translation.shape:", sk_motion.global_translation.shape)  # [1000, 31, 3]
        
        # Step 6: 映射到 33 bodies
        body_names = robot_config.body_names  # 33
        node_names = skeleton_tree.node_names  # 31
        # 找到缺失 bodies
        missing = [name for name in body_names if name not in node_names]
        print("Missing bodies in skeleton_tree:", missing)
        
        # 假设缺失的是 hands，定义父 bodies (如果缺失不同，调整此 map)
        parent_map = {
            'left_rubber_hand': 'left_wrist_yaw_link',
            'right_rubber_hand': 'right_wrist_yaw_link',
            # 如果有其他缺失，如 'head': 'torso_link'
        }
        
        # 创建 33 形状的张量
        global_translation = torch.zeros(H, len(body_names), 3, device=device)
        global_rotation = torch.zeros(H, len(body_names), 4, device=device)
        local_rotation = torch.zeros(H, len(body_names), 4, device=device)
        local_rotation[:, :, 3] = 1.0  # unit quat for all, will overwrite
        
        # 映射加载的 31
        for i, name in enumerate(node_names):
            j = body_names.index(name)
            global_translation[:, j, :] = sk_motion.global_translation[:, i, :]
            global_rotation[:, j, :] = sk_motion.global_rotation[:, i, :]
            local_rotation[:, j, :] = sk_motion.local_rotation[:, i, :]
        
        # 对于缺失，复制父
        for m in missing:
            if m in parent_map:
                p = parent_map[m]
                p_j = body_names.index(p)
                j = body_names.index(m)
                global_translation[:, j, :] = global_translation[:, p_j, :]
                global_rotation[:, j, :] = global_rotation[:, p_j, :]
                # local_rotation for missing remains unit (fixed joint)
            else:
                print(f"No parent defined for missing body: {m}")
                return
        
        # 计算 global_angular_velocity [H, 33, 3]
        global_angular_velocity = torch.zeros(H, len(body_names), 3, device=device)
        if H > 1:
            for t in range(H-1):
                dq = quat_multiply(global_rotation[t+1], quat_conjugate(global_rotation[t]))
                theta = 2 * torch.acos(torch.clamp(dq[..., 3], -1.0, 1.0)).unsqueeze(-1)
                axis = dq[..., :3] / (torch.sin(theta / 2) + 1e-8)
                global_angular_velocity[t] = axis * theta / dt
            global_angular_velocity[-1] = global_angular_velocity[-2]  # pad last
        
        # 计算 global_velocity [H, 33, 3]
        global_velocity = torch.zeros(H, len(body_names), 3, device=device)
        if H > 1:
            global_velocity[1:] = (global_translation[1:] - global_translation[:-1]) / dt
            global_velocity[0] = global_velocity[1]  # pad first
        
        # 保存
        os.makedirs(os.path.dirname(output_npy_path), exist_ok=True)
        motion_data = {
            'dof_pos': actuated_dof_pos.cpu(),  # [H, 29]
            'dof_vels': dof_vels.cpu(),  # [H, 29]
            'fps': fps,
            'local_rotation': local_rotation.cpu(),  # [H, 33, 4]
            'global_rotation': global_rotation.cpu(),  # [H, 33, 4]
            'root_translation': sk_motion.root_translation.cpu(),  # [H, 3]
            'global_translation': global_translation.cpu(),  # [H, 33, 3]
            'global_root_velocity': torch.tensor(lin_vel).cpu(),  # [H, 3]
            'global_root_angular_velocity': torch.tensor(base_ang_vel).cpu(),  # [H, 3]
            'global_angular_velocity': global_angular_velocity.cpu(),  # [H, 33, 3]
            'global_velocity': global_velocity.cpu()  # [H, 33, 3]
        }
        torch.save(motion_data, output_npy_path, pickle_protocol=4)
        print(f"Saved MotionLib-compatible npy: {output_npy_path}")
    except Exception as e:
        print(f"Error building/saving motion: {e}")

if __name__ == "__main__":
    weights_path = '/home/dataset/workspace/ProtoMotions2/scae/logs/flat_mit_humanoid/fld/dynamics_training2/20250813215800/model_4200.pt'
    statistics_path = '/home/dataset/workspace/ProtoMotions2/scae/logs/flat_mit_humanoid/fld/dynamics_training2/20250813215800/statistics.pt'
    mjcf_path = '/home/dataset/workspace/ProtoMotions/protomotions/data/assets/mjcf/g1.xml'
    output_npy_path = '/home/dataset/workspace/ProtoMotions/data/fld_motion.npy'
    import os
    print("MJCF path exists:", os.path.exists(mjcf_path))
    generate_fld_to_motion_npy(weights_path, statistics_path, mjcf_path, output_npy_path)


# import torch
# from poselib.core.rotation3d import transform_from_rotation_translation
# r = torch.rand(1, 4, device='cuda' if torch.cuda.is_available() else 'cpu')
# t = None
# try:
#     result = transform_from_rotation_translation(r, t)
#     print("Test success:", result.device)
# except Exception as e:
#     print("Test error:", str(e))