# import xml.etree.ElementTree as ET
# from typing import List

# # 从你的 robot_config 复制这些列表（或直接导入你的脚本）
# body_names_config = ['pelvis', 'head', 'left_hip_pitch_link', 'left_hip_roll_link', 'left_hip_yaw_link', 'left_knee_link', 'left_ankle_pitch_link', 'left_ankle_roll_link', 'right_hip_pitch_link', 'right_hip_roll_link', 'right_hip_yaw_link', 'right_knee_link', 'right_ankle_pitch_link', 'right_ankle_roll_link', 'waist_yaw_link', 'waist_roll_link', 'torso_link', 'left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_shoulder_yaw_link', 'left_elbow_link', 'left_wrist_roll_link', 'left_wrist_pitch_link', 'left_wrist_yaw_link', 'right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_shoulder_yaw_link', 'right_elbow_link', 'right_wrist_roll_link', 'right_wrist_pitch_link', 'right_wrist_yaw_link']
# dof_names_config = ['floating_base_joint', 'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
# mjcf_path = '/home/dataset/workspace/ProtoMotions/protomotions/data/assets/mjcf/g1.xml'

# def extract_mjcf_names(xml_path: str) -> (List[str], List[str]):
#     try:
#         tree = ET.parse(xml_path)
#         root = tree.getroot()
        
#         body_names = []
#         dof_names = []
        
#         # 递归提取所有 body name 和 joint name
#         def recurse(node):
#             if node.tag == 'body' and 'name' in node.attrib:
#                 body_names.append(node.attrib['name'])
#             for child in node:
#                 if child.tag == 'joint' and 'name' in child.attrib:
#                     dof_names.append(child.attrib['name'])
#                 recurse(child)
        
#         recurse(root)
#         return body_names, dof_names
#     except Exception as e:
#         print(f"Error parsing MJCF: {e}")
#         return [], []

# # 提取 MJCF 中的 names
# mjcf_body_names, mjcf_dof_names = extract_mjcf_names(mjcf_path)

# # 比较
# body_match = set(body_names_config) == set(mjcf_body_names)
# dof_match = set(dof_names_config) == set(mjcf_dof_names)

# print("Body names in config:", body_names_config)
# print("Body names in MJCF:", mjcf_body_names)
# print("Body names match:", body_match)

# print("\nDOF names in config:", dof_names_config)
# print("DOF names in MJCF:", mjcf_dof_names)
# print("DOF names match:", dof_match)

# if not body_match or not dof_match:
#     print("\nMismatch detected. Suggested adjustments:")
#     missing_bodies = set(mjcf_body_names) - set(body_names_config)
#     extra_bodies = set(body_names_config) - set(mjcf_body_names)
#     print("Missing bodies in config:", missing_bodies)
#     print("Extra bodies in config:", extra_bodies)
    
#     missing_dofs = set(mjcf_dof_names) - set(dof_names_config)
#     extra_dofs = set(dof_names_config) - set(mjcf_dof_names)
#     print("Missing DOFs in config:", missing_dofs)
#     print("Extra DOFs in config:", extra_dofs)

import xml.etree.ElementTree as ET
mjcf_path = '/home/dataset/workspace/ProtoMotions/protomotions/data/assets/mjcf/g1.xml'
tree = ET.parse(mjcf_path)
root = tree.getroot()
for body in root.iter('body'):
    name = body.get('name')
    pos = body.get('pos')
    print(f"Body {name}: pos = {pos}")