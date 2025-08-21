# # import os
# # import yaml
# # import glob
# # import torch

# # def get_frame_count(npy_path):
# #     try:
# #         data = torch.load(npy_path, map_location="cpu")

# #         if isinstance(data, dict):
# #             if "poses" in data:
# #                 return data["poses"].shape[0]
# #             for v in data.values():
# #                 if isinstance(v, torch.Tensor):
# #                     return v.shape[0]
# #         elif isinstance(data, torch.Tensor):
# #             return data.shape[0]
# #     except Exception as e:
# #         print(f"❌ 无法读取帧数: {npy_path} -> {e}")
# #     return None

# # def try_find_real_file(npy_path, base_path):
# #     if os.path.exists(npy_path):
# #         return npy_path

# #     rel_parts = npy_path.replace(base_path, "").lstrip(os.sep).split(os.sep)

# #     for i, part in enumerate(rel_parts):
# #         if (
# #             ("c3d" in part or part.startswith("s"))
# #             and not part.endswith("_retargeted")
# #             and not part.endswith("-g1_retargeted")
# #         ):
# #             search_root = os.path.join(base_path, *rel_parts[:i])
# #             pattern = os.path.join(search_root, f"{part}*retargeted")
# #             matches = glob.glob(pattern)
# #             if matches:
# #                 rel_parts[i] = os.path.basename(matches[0])
# #                 alt_path = os.path.join(base_path, *rel_parts)
# #                 if os.path.exists(alt_path):
# #                     return alt_path
# #     return None

# # def build_motion_yaml(fps_dict, base_path, output_path="motions.yaml"):
# #     motions = []
# #     for idx, (rel_path, fps) in enumerate(fps_dict.items()):
# #         orig_path = os.path.join(base_path, rel_path)
# #         real_path = try_find_real_file(orig_path, base_path)
# #         if not real_path:
# #             print(f"⚠️ 文件不存在: {orig_path}")
# #             continue

# #         num_frames = get_frame_count(real_path)
# #         if not num_frames:
# #             print(f"⚠️ 无法读取帧数: {real_path}")
# #             continue

# #         duration = num_frames / float(fps)

# #         motions.append({
# #             "file": real_path,
# #             "fps": float(fps),
# #             "idx": idx,
# #             "sub_motions": [{
# #                 "idx": idx,
# #                 "timings": {
# #                     "start": 0.0,
# #                     "end": float(duration)
# #                 },
# #                 "weight": 1.0
# #             }]
# #         })

# #     with open(output_path, "w") as f:
# #         yaml.dump({"motions": motions}, f, allow_unicode=True)
# #     print(f"✅ motions.yaml 已保存至 {output_path}，共 {len(motions)} 个 motion")

# # if __name__ == "__main__":
# #     # 配置项
# #     base_folder = "/hpc/home/connect.yfang870/workspace/ACCAD"
# #     motion_fps_yaml = "/hpc/home/connect.yfang870/workspace/ProtoMotions/data/yaml_files/motion_fps_smplx.yaml"
# #     output_yaml = "motions.yaml"

# #     with open(motion_fps_yaml, "r") as f:
# #         fps_data = yaml.safe_load(f)

# #     build_motion_yaml(fps_data, base_path=base_folder, output_path=output_yaml)










# # import os
# # import yaml
# # import torch
# # from pathlib import Path

# # def extract_fps_from_retargeted_npy(root_dir):
# #     motion_fps = {}

# #     for dirpath, _, filenames in os.walk(root_dir):
# #         if not dirpath.endswith("_retargeted"):
# #             continue  # 只处理 retargeted 文件夹

# #         for fname in filenames:
# #             if not fname.endswith(".npy"):
# #                 continue

# #             fpath = os.path.join(dirpath, fname)
# #             try:
# #                 data = torch.load(fpath, map_location="cpu")
# #                 fps = data.get("fps", None)

# #                 if fps is None:
# #                     print(f"⚠️ 未找到 fps 字段: {fpath}")
# #                     continue

# #                 # 构建相对路径 key（与 motion_fps_smplx.yaml 相似风格）
# #                 rel_path = os.path.relpath(fpath, root_dir).replace(" ", "_")
# #                 motion_fps[rel_path] = int(fps)

# #             except Exception as e:
# #                 print(f"❌ 加载失败: {fpath} -> {e}")

# #     return motion_fps

# # def save_fps_yaml(fps_dict, output_path):
# #     with open(output_path, "w") as f:
# #         yaml.dump(fps_dict, f, allow_unicode=True)
# #     print(f"✅ 写入成功: {output_path}（共 {len(fps_dict)} 条目）")

# # if __name__ == "__main__":
# #     # ✅ 请根据需要修改路径：
# #     root_dir = "/hpc/home/connect.yfang870/workspace/ACCAD"
# #     output_yaml = "motion_fps_retargeted.yaml"

# #     fps_data = extract_fps_from_retargeted_npy(root_dir)
# #     save_fps_yaml(fps_data, output_yaml)




# import os
# import yaml
# import torch

# def extract_fps_and_frame_count(npy_path):
#     try:
#         data = torch.load(npy_path, map_location="cpu")
#         fps = data.get("fps", None)
#         if fps is None:
#             print(f"⚠️ 缺失 fps 字段: {npy_path}")
#             return None, None

#         for v in data.values():
#             if isinstance(v, torch.Tensor):
#                 frame_count = v.shape[0]
#                 return float(fps), int(frame_count)

#         print(f"⚠️ 找不到张量字段: {npy_path}")
#         return None, None

#     except Exception as e:
#         print(f"❌ 加载失败: {npy_path} -> {e}")
#         return None, None

# def collect_stageii_motions(base_dir):
#     motions = []
#     idx = 0
#     for root, _, files in os.walk(base_dir):
#         if not root.endswith("_retargeted"):
#             continue
#         for fname in files:
#             if not fname.endswith(".npy"):
#                 continue
#             fpath = os.path.join(root, fname)
#             fps, frames = extract_fps_and_frame_count(fpath)
#             if not fps or not frames:
#                 continue

#             duration = frames / fps

#             motions.append({
#                 "file": fpath,
#                 "fps": fps,
#                 "idx": idx,
#                 "sub_motions": [{
#                     "idx": idx,
#                     "timings": {
#                         "start": 0.0,
#                         "end": duration
#                     },
#                     "weight": 1.0
#                 }]
#             })
#             idx += 1
#     return motions

# def save_motions_yaml(motions, output_path="motions.yaml"):
#     with open(output_path, "w") as f:
#         yaml.dump({"motions": motions}, f, allow_unicode=True)
#     print(f"✅ motions.yaml 写入完成，包含 {len(motions)} 条目")

# if __name__ == "__main__":
#     base_folder = "/hpc/home/connect.yfang870/workspace/ACCAD"
#     output_yaml = "motions.yaml"

#     motions = collect_stageii_motions(base_folder)
#     save_motions_yaml(motions, output_yaml)





import os
import yaml
import torch
import joblib
from pathlib import Path

# --- occlusion 相关工具 ---

class ProcessingOptions:
    def __init__(self, ignore_occlusions: bool = True, occlusion_bound_thresh: int = 10):
        self.ignore_occlusions = ignore_occlusions
        self.occlusion_bound_thresh = occlusion_bound_thresh
        self.occlusion = 0
        self.occlusion_bound = 0

def is_valid_motion(
    occlusion_record,
    motion_key: str,
    options: ProcessingOptions,
):
    """
    根据 occlusion 数据判断此 motion 是否有效。
    - 如果 ignore_occlusions 且有 occlusion 记录，则：
        * issue 为 sitting/airborne 且 idxes[0] >= thresh：可恢复
        * 否则计为 irrecoverable
    """
    if options.ignore_occlusions and occlusion_record:
        issue = occlusion_record.get("issue", "")
        idxes = occlusion_record.get("idxes", [])
        if issue in ("sitting", "airborne") and idxes:
            bound = idxes[0]
            if bound < options.occlusion_bound_thresh:
                options.occlusion_bound += 1
                print(f"❌ 边界太小: {motion_key}, bound={bound}")
                return False
            else:
                return True
        else:
            options.occlusion += 1
            print(f"❌ 无法恢复 occlusion: {motion_key}, issue={issue}")
            return False
    return True

# --- 主流程 ---

def extract_fps_and_frame_count(npy_path):
    try:
        data = torch.load(npy_path, map_location="cpu")
        fps = data.get("fps", None)
        if fps is None:
            print(f"⚠️ 缺失 fps 字段: {npy_path}")
            return None, None
        for v in data.values():
            if isinstance(v, torch.Tensor):
                return float(fps), int(v.shape[0])
        print(f"⚠️ 找不到张量字段: {npy_path}")
    except Exception as e:
        print(f"❌ 加载失败: {npy_path} -> {e}")
    return None, None

def collect_filtered_motions(base_dir, occlusion_data, options: ProcessingOptions):
    motions = []
    idx = 0
    for root, _, files in os.walk(base_dir):
        if not root.endswith("_retargeted"):
            continue
        for fname in files:
            if not fname.endswith(".npy"):
                continue

            fpath = os.path.join(root, fname)
            # 1) 计算相对路径，生成 occlusion key
            rel = os.path.relpath(fpath, base_dir).replace(os.sep, "/")
            joined = "_".join(rel.split("/"))
            occlusion_key = f"0-{joined}"[:-4]  # 去掉末尾 ".npy"

            # 2) 检查 occlusion 过滤
            occl_rec = occlusion_data.get(occlusion_key, {})
            if not is_valid_motion(occl_rec, occlusion_key, options):
                continue

            # 3) 读取 fps 和帧数
            fps, frames = extract_fps_and_frame_count(fpath)
            if fps is None or frames is None:
                continue

            duration = frames / fps
            motions.append({
                "file": fpath,
                "fps": fps,
                "idx": idx,
                "sub_motions": [{
                    "idx": idx,
                    "timings": {"start": 0.0, "end": duration},
                    "weight": 1.0
                }]
            })
            idx += 1

    # 打印统计
    print(f"✅ 最终保留 motions: {len(motions)}")
    print(f"⏸️ occlusion 不可恢复: {options.occlusion}")
    print(f"⚠️ occlusion 边界太小: {options.occlusion_bound}")
    return motions

def save_motions_yaml(motions, output_path="motions_filtered.yaml"):
    with open(output_path, "w") as f:
        yaml.dump({"motions": motions}, f, allow_unicode=True)
    print(f"✅ 保存至 {output_path}，共 {len(motions)} 条目")

if __name__ == "__main__":
    # —— 配置项 —— 
    base_folder = "/hpc/home/connect.yfang870/workspace/ACCAD"
    occlusion_data_path = Path("/hpc/home/connect.yfang870/workspace/ProtoMotions/data/amass/amassx_occlusion_v1.pkl")
    output_yaml = "motions_filtered.yaml"

    # 加载 occlusion 数据
    occlusion_data = joblib.load(occlusion_data_path)

    # 初始化过滤选项（ignore_occlusions=True 可在需要时设为 False）
    options = ProcessingOptions(ignore_occlusions=True, occlusion_bound_thresh=10)

    motions = collect_filtered_motions(base_folder, occlusion_data, options)
    save_motions_yaml(motions, output_yaml)
