# import numpy as np

# file_path = '/home/lsf_storage/dataset/workspace/AMASSX_train/ACCAD-g1_retargeted/Female1General_c3d/A5___pick_up_box_stageii.npy'
# data = np.load(file_path, allow_pickle=True)
# print("Type:", type(data))

# # 如果是 npz 文件
# if isinstance(data, np.lib.npyio.NpzFile):
#     print("NPZ file loaded")
#     # 查看包含的文件名
#     print("Keys:", list(data.files))
#     # 提取其中的第一个数组数据
#     array_data = data[list(data.files)[0]]  # 取第一个文件的数据
#     print("Array data:", array_data)
# else:
#     print("Data is not a NPZ file")



# import numpy as np

# # 假设这是你加载的文件路径
# file_path = '/home/lsf_storage/dataset/workspace/AMASSX_train/ACCAD-g1_retargeted/Female1General_c3d/A5___pick_up_box_stageii.npy' 

# # 加载文件
# data = np.load(file_path, allow_pickle=True)

# # 检查数据的结构，打印键名
# if isinstance(data, np.lib.npyio.NpzFile):
#     print(f"NPZ file loaded with keys: {data.files}")
#     # 可以进一步查看每个文件的内容
#     for key in data.files:
#         print(f"Key: {key}, Value: {data[key]}")
# else:
#     print("Loaded data:", data)

# # 检查是否包含 'rotation' 键
# if 'rotation' not in data:
#     print("Warning: 'rotation' key is missing in the data.")



# import numpy as np
# import os

# dataset_dir = '/home/lsf_storage/dataset/workspace/AMASSX_train/ACCAD-g1_retargeted/Female1General_c3d/'
# problem_files = []

# for file_name in os.listdir(dataset_dir):
#     if file_name.endswith('.npy') or file_name.endswith('.npz'):
#         file_path = os.path.join(dataset_dir, file_name)
#         try:
#             raw = np.load(file_path, allow_pickle=True)
#             if isinstance(raw, np.lib.npyio.NpzFile):
#                 d = dict(raw)  # 强制转换为 dict，模拟 poselib
#             else:
#                 d = raw
#             if not isinstance(d, dict):
#                 problem_files.append(file_name)
#                 print(f"问题文件: {file_name} - 无法转换为 dict")
#             else:
#                 print(f"正常文件: {file_name} - 键: {list(d.keys())}")  # 可选：打印键以验证
#         except Exception as e:
#             problem_files.append(file_name)
#             print(f"加载失败: {file_name} - 错误: {e}")

# print(f"总问题文件数: {len(problem_files)}")
# if problem_files:
#     print("问题文件列表:", problem_files)

# import numpy as np
# import pickle
# import zipfile
# import torch
# from pathlib import Path

# def smart_convert(src_path, dst_path):
#     try:
#         # 检查是不是 zip/npz 格式
#         if zipfile.is_zipfile(src_path):
#             data = np.load(src_path, allow_pickle=True)
#             arr = data[data.files[0]]
#             # bytes 说明是 pickle 或 torch.save 存的
#             if isinstance(arr, bytes):
#                 # 先试 torch.load
#                 try:
#                     obj = torch.load(src_path)
#                     print(f"[torch.load] OK: {src_path}")
#                 except Exception:
#                     # 再试 pickle.loads
#                     try:
#                         obj = pickle.loads(arr)
#                         print(f"[pickle.loads] OK: {src_path}")
#                     except Exception:
#                         print(f"[ERROR] Can't decode bytes in {src_path}")
#                         return
#             else:
#                 obj = arr
#             # --------- 这里加自动补 __name__ 字段 ---------
#             if isinstance(obj, dict) or isinstance(obj, np.lib.npyio.OrderedDict):
#                 if "__name__" not in obj:
#                     obj["__name__"] = "SkeletonMotion"  # 改成你的 Loader 期望的名字
#                 np.save(dst_path, obj)
#                 print(f"Saved true npy: {dst_path}")
#             else:
#                 print(f"[ERROR] Not dict type in {src_path}: {type(obj)}")
#         else:
#             print(f"Skipping true npy: {src_path}")
#     except Exception as e:
#         print(f"[FATAL] Failed to convert {src_path}: {e}")

# def batch_convert(src_folder, dst_folder):
#     src_folder = Path(src_folder)
#     dst_folder = Path(dst_folder)
#     for f in src_folder.rglob("*.npy"):
#         rel_path = f.relative_to(src_folder)
#         out_path = dst_folder / rel_path
#         out_path.parent.mkdir(parents=True, exist_ok=True)
#         smart_convert(f, out_path)

# if __name__ == "__main__":
#     src_folder = "/hpc/home/connect.yfang870/workspace/ACCAD"
#     dst_folder = "/hpc/home/connect.yfang870/workspace/ACCADnpy"
#     batch_convert(src_folder, dst_folder)


# import numpy as np
# import pickle
# import zipfile
# import torch
# from pathlib import Path

# def smart_convert(src_path, dst_path):
#     try:
#         # 检查是不是 zip/npz 格式
#         if zipfile.is_zipfile(src_path):
#             data = np.load(src_path, allow_pickle=True)
#             arr = data[data.files[0]]
#             # bytes 说明是 pickle 或 torch.save 存的
#             if isinstance(arr, bytes):
#                 # 先试 torch.load
#                 try:
#                     obj = torch.load(src_path)
#                     print(f"[torch.load] OK: {src_path}")
#                 except Exception:
#                     # 再试 pickle.loads
#                     try:
#                         obj = pickle.loads(arr)
#                         print(f"[pickle.loads] OK: {src_path}")
#                     except Exception:
#                         print(f"[ERROR] Can't decode bytes in {src_path}")
#                         return
#             else:
#                 obj = arr

#             # 必须是 dict/OrderedDict 且有 SkeletonMotion 所需字段
#             required_keys = [
#                 'rotation', 'root_translation',
#                 'global_velocity', 'global_angular_velocity',
#                 'skeleton_tree', 'is_local', 'fps'
#             ]
#             if isinstance(obj, dict) or isinstance(obj, np.lib.npyio.OrderedDict):
#                 missing = [k for k in required_keys if k not in obj]
#                 if missing:
#                     print(f"[ERROR] {src_path} 缺少字段：{missing}，已跳过！")
#                     return
#                 if "__name__" not in obj:
#                     obj["__name__"] = "SkeletonMotion"  # 根据实际需要更改
#                 np.save(dst_path, obj)
#                 print(f"Saved true npy: {dst_path}")
#             else:
#                 print(f"[ERROR] Not dict type in {src_path}: {type(obj)}")
#         else:
#             print(f"Skipping true npy: {src_path}")
#     except Exception as e:
#         print(f"[FATAL] Failed to convert {src_path}: {e}")

# def batch_convert(src_folder, dst_folder):
#     src_folder = Path(src_folder)
#     dst_folder = Path(dst_folder)
#     for f in src_folder.rglob("*.npy"):
#         rel_path = f.relative_to(src_folder)
#         out_path = dst_folder / rel_path
#         out_path.parent.mkdir(parents=True, exist_ok=True)
#         smart_convert(f, out_path)

# if __name__ == "__main__":
#     src_folder = "/hpc/home/connect.yfang870/workspace/ACCAD"
#     dst_folder = "/hpc/home/connect.yfang870/workspace/ACCADnpy"
#     batch_convert(src_folder, dst_folder)


# #!/usr/bin/env python3
# import yaml
# from pathlib import Path

# # —— 根据你实际路径修改 —— #
# A_YAML = Path("/hpc/home/connect.yfang870/workspace/ProtoMotions/data/yaml_files/amassx_train.yaml")
# B_YAML = Path("/hpc/home/connect.yfang870/workspace/ProtoMotions/data/yaml_files/train.yaml")
# # —— 结束配置 —— #

# def simplify(path_str):
#     """
#     提取匹配 key：
#       - session：倒数第二级目录名
#       - base：去掉末尾的 _poses 或 _stageii 后的剩余部分
#     """
#     p = Path(path_str)
#     session = p.parent.name
#     stem = p.stem
#     for suffix in ("_poses", "_stageii"):
#         if stem.endswith(suffix):
#             stem = stem[:-len(suffix)]
#             break
#     return session, stem

# def load_motions(path: Path):
#     data = yaml.safe_load(path.read_text())
#     if not isinstance(data, dict) or 'motions' not in data:
#         raise ValueError(f"{path} 必须包含顶层 'motions:'")
#     motions = data['motions']
#     if not isinstance(motions, list):
#         raise ValueError(f"{path} 中 'motions' 不是列表！")
#     return motions

# def main():
#     A = load_motions(A_YAML)
#     B = load_motions(B_YAML)

#     # 构造 A、B 各自的 key 集合
#     A_keys = { simplify(m['file']) for m in A if 'file' in m }
#     B_keys = { simplify(m['file']) for m in B if 'file' in m }

#     # 找出 B 有、A 没有的 key
#     diff_keys = B_keys - A_keys

#     # 收集这些 key 在 B 中对应的 idx
#     missing_idxs = [
#         m.get('idx')
#         for m in B
#         if 'file' in m and simplify(m['file']) in diff_keys
#     ]

#     # 输出结果
#     print("===== B 有但 A 没有的条目 idx 列表 =====")
#     print(missing_idxs)
#     print(f"\n共计 {len(missing_idxs)} 个条目。")

# if __name__ == "__main__":
#     main()


# #!/usr/bin/env python3
# import yaml
# from pathlib import Path

# # —— 修改为你的实际路径 —— #
# C_YAML = Path("/hpc/home/connect.yfang870/workspace/ProtoMotions/data/yaml_files/train_filr.yaml")
# D_YAML = Path("/hpc/home/connect.yfang870/workspace/ProtoMotions/data/yaml_files/train_reindexed.yaml")
# # —— 结束配置 —— #

# def main():
#     # 1. 载入 C.yaml
#     data = yaml.safe_load(C_YAML.read_text())
#     motions = data.get("motions", [])
    
#     # 2. 重新给每个 motion 排序 idx
#     for new_idx, motion in enumerate(motions):
#         motion["idx"] = new_idx

#     # 3. 写出到 D.yaml（train_reindexed.yaml）
#     out = {"motions": motions}
#     D_YAML.write_text(
#         yaml.safe_dump(
#             out,
#             sort_keys=False,
#             allow_unicode=True,
#             default_flow_style=False
#         )
#     )
#     print(f"✅ 已生成新的 D.yaml：{D_YAML}，共 {len(motions)} 条记录，idx 已从 0 排到 {len(motions)-1}。")

# if __name__ == "__main__":
#     main()



#改所有fps为30
import sys
import yaml

def modify_yaml_fps(input_file, output_file):
    with open(input_file, 'r') as f:
        data = yaml.safe_load(f)
    
    # Assuming the structure is {'motions': [...]}
    if 'motions' in data:
        for motion in data['motions']:
            if 'fps' in motion:
                motion['fps'] = 30
    
    with open(output_file, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python script.py input.yaml output.yaml")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    modify_yaml_fps(input_file, output_file)
    print(f"Modified YAML saved to {output_file}")