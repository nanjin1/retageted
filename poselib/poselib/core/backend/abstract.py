# # Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
# # NVIDIA CORPORATION and its licensors retain all intellectual property
# # and proprietary rights in and to this software, related documentation
# # and any modifications thereto.  Any use, reproduction, disclosure or
# # distribution of this software and related documentation without an express
# # license agreement from NVIDIA CORPORATION is strictly prohibited.

# from abc import ABCMeta, abstractmethod, abstractclassmethod
# from collections import OrderedDict
# import json

# import numpy as np
# import os

# TENSOR_CLASS = {}


# def register(name):
#     global TENSOR_CLASS

#     def core(tensor_cls):
#         TENSOR_CLASS[name] = tensor_cls
#         return tensor_cls

#     return core


# def _get_cls(name):
#     global TENSOR_CLASS
#     return TENSOR_CLASS[name]


# class NumpyEncoder(json.JSONEncoder):
#     """ Special json encoder for numpy types """

#     def default(self, obj):
#         if isinstance(
#             obj,
#             (
#                 np.int_,
#                 np.intc,
#                 np.intp,
#                 np.int8,
#                 np.int16,
#                 np.int32,
#                 np.int64,
#                 np.uint8,
#                 np.uint16,
#                 np.uint32,
#                 np.uint64,
#             ),
#         ):
#             return int(obj)
#         elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
#             return float(obj)
#         elif isinstance(obj, (np.ndarray,)):
#             return dict(__ndarray__=obj.tolist(), dtype=str(obj.dtype), shape=obj.shape)
#         return json.JSONEncoder.default(self, obj)


# def json_numpy_obj_hook(dct):
#     if isinstance(dct, dict) and "__ndarray__" in dct:
#         data = np.asarray(dct["__ndarray__"], dtype=dct["dtype"])
#         return data.reshape(dct["shape"])
#     return dct


# class Serializable:
#     """ Implementation to read/write to file.
#     All class the is inherited from this class needs to implement to_dict() and 
#     from_dict()
#     """

#     @abstractclassmethod
#     def from_dict(cls, dict_repr, *args, **kwargs):
#         """ Read the object from an ordered dictionary

#         :param dict_repr: the ordered dictionary that is used to construct the object
#         :type dict_repr: OrderedDict
#         :param args, kwargs: the arguments that need to be passed into from_dict()
#         :type args, kwargs: additional arguments
#         """
#         pass

#     @abstractmethod
#     def to_dict(self):
#         """ Construct an ordered dictionary from the object
        
#         :rtype: OrderedDict
#         """
#         pass

#     # @classmethod
#     # def from_file(cls, path, *args, **kwargs):
#     #     """ Read the object from a file (either .npy or .json)

#     #     :param path: path of the file
#     #     :type path: string
#     #     :param args, kwargs: the arguments that need to be passed into from_dict()
#     #     :type args, kwargs: additional arguments
#     #     """
#     #     if path.endswith(".json"):
#     #         with open(path, "r") as f:
#     #             d = json.load(f, object_hook=json_numpy_obj_hook)
#     #     elif path.endswith(".npy"):
#     #         d = np.load(path, allow_pickle=True).item()
#     #     else:
#     #         assert False, "failed to load {} from {}".format(cls.__name__, path)
#     #     assert d["__name__"] == cls.__name__, "the file belongs to {}, not {}".format(
#     #         d["__name__"], cls.__name__
#     #     )
#     #     return cls.from_dict(d, *args, **kwargs)
#     @classmethod
#     def from_file(cls, path, *args, **kwargs):
#         """Read the object from a file (.npy, .npz, .json), with strong checking."""
#         print(f"[Serializable.from_file] Try to load: {path}")

#         if "rotation" not in dict_repr:
#             # 处理缺少 'rotation' 键的情况，可能是设置一个默认值或跳过
#             print("Warning: 'rotation' key is missing.")
#             rotation = None  # 或者根据需要设置一个默认值
#         else:
#             rotation = dict_repr["rotation"]
#         # 继续处理其他字段

#         # 检查文件是否存在
#         if not os.path.isfile(path):
#             raise FileNotFoundError(f"[Serializable.from_file] File does not exist: {path}")

#         # JSON 文件
#         if path.endswith(".json"):
#             with open(path, "r") as f:
#                 d = json.load(f, object_hook=json_numpy_obj_hook)

#         # NPZ 或 NPY 文件（统一处理）
#         elif path.endswith((".npz", ".npy")):
#             raw = np.load(path, allow_pickle=True)
#             if isinstance(raw, np.lib.npyio.NpzFile):
#                 d = dict(raw)  # 显式转换为 dict，如果是 NpzFile
#             elif hasattr(raw, "item"):
#                 d = raw.item()  # 对于单一对象的 .npy
#             else:
#                 d = raw
#             if not isinstance(d, dict):
#                 raise ValueError(f"[Serializable.from_file] File {path} did not contain a dict!")

#         else:
#             print(f"[Serializable.from_file] INVALID FILE SUFFIX: {path}")
#             raise ValueError(f"[Serializable.from_file] failed to load {cls.__name__} from {path!r}")

#         # 处理缺失的 __name__ 字段
#         if "__name__" not in d:
#             print(f"[Serializable.from_file] WARNING: {path} does not contain __name__. Assigning default value.")
#             d["__name__"] = cls.__name__  # 给 __name__ 字段一个默认值

#         # 校验类型
#         assert d["__name__"] == cls.__name__, (
#             f"the file belongs to {d['__name__']}, not {cls.__name__}"
#         )

#         return cls.from_dict(d, *args, **kwargs)


#     def to_file(self, path: str) -> None:
#         """ Write the object to a file (either .npy or .json)

#         :param path: path of the file
#         :type path: string
#         """
#         if os.path.dirname(path) != "" and not os.path.exists(os.path.dirname(path)):
#             os.makedirs(os.path.dirname(path))
#         d = self.to_dict()
#         d["__name__"] = self.__class__.__name__
#         if path.endswith(".json"):
#             with open(path, "w") as f:
#                 json.dump(d, f, cls=NumpyEncoder, indent=4)
#         elif path.endswith(".npy"):
#             np.save(path, d)






# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from abc import ABCMeta, abstractmethod, abstractclassmethod
from collections import OrderedDict
import json

import numpy as np
import os

TENSOR_CLASS = {}


def register(name):
    global TENSOR_CLASS

    def core(tensor_cls):
        TENSOR_CLASS[name] = tensor_cls
        return tensor_cls

    return core


def _get_cls(name):
    global TENSOR_CLASS
    return TENSOR_CLASS[name]


class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """

    def default(self, obj):
        if isinstance(
            obj,
            (
                np.int_,
                np.intc,
                np.intp,
                np.int8,
                np.int16,
                np.int32,
                np.int64,
                np.uint8,
                np.uint16,
                np.uint32,
                np.uint64,
            ),
        ):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return dict(__ndarray__=obj.tolist(), dtype=str(obj.dtype), shape=obj.shape)
        return json.JSONEncoder.default(self, obj)


def json_numpy_obj_hook(dct):
    if isinstance(dct, dict) and "__ndarray__" in dct:
        data = np.asarray(dct["__ndarray__"], dtype=dct["dtype"])
        return data.reshape(dct["shape"])
    return dct


class Serializable:
    """ Implementation to read/write to file.
    All class the is inherited from this class needs to implement to_dict() and 
    from_dict()
    """

    @abstractclassmethod
    def from_dict(cls, dict_repr, *args, **kwargs):
        """ Read the object from an ordered dictionary

        :param dict_repr: the ordered dictionary that is used to construct the object
        :type dict_repr: OrderedDict
        :param args, kwargs: the arguments that need to be passed into from_dict()
        :type args, kwargs: additional arguments
        """
        pass

    @abstractmethod
    def to_dict(self):
        """ Construct an ordered dictionary from the object
        
        :rtype: OrderedDict
        """
        pass

    @classmethod
    def from_file(cls, path, *args, **kwargs):
        """Read the object from a file (.npy, .npz, .json), with strong checking."""
        print(f"[Serializable.from_file] Try to load: {path}")

        # 检查文件是否存在
        if not os.path.isfile(path):
            raise FileNotFoundError(f"[Serializable.from_file] File does not exist: {path}")

        # JSON 文件
        if path.endswith(".json"):
            with open(path, "r") as f:
                d = json.load(f, object_hook=json_numpy_obj_hook)

        # NPZ 或 NPY 文件（统一处理）
        elif path.endswith((".npz", ".npy")):
            raw = np.load(path, allow_pickle=True)
            if isinstance(raw, np.lib.npyio.NpzFile):
                d = dict(raw)  # 显式转换为 dict，如果是 NpzFile
            elif hasattr(raw, "item"):
                d = raw.item()  # 对于单一对象的 .npy
            else:
                d = raw
            if not isinstance(d, dict):
                raise ValueError(f"[Serializable.from_file] File {path} did not contain a dict!")

        else:
            print(f"[Serializable.from_file] INVALID FILE SUFFIX: {path}")
            raise ValueError(f"[Serializable.from_file] failed to load {cls.__name__} from {path!r}")

        # 处理缺失的 __name__ 字段
        if "__name__" not in d:
            print(f"[Serializable.from_file] WARNING: {path} does not contain __name__. Assigning default value.")
            d["__name__"] = cls.__name__  # 给 __name__ 字段一个默认值

        # 检查并处理缺失的 rotation 字段（如果需要的话）
        # 注意：这个检查可能应该在具体的子类中进行，而不是在这里
        # 如果确实需要在这里检查，可以这样做：
        if "rotation" not in d:
            print(f"[Serializable.from_file] WARNING: 'rotation' key is missing in {path}")
            # 注意：我们不在这里设置默认值，让 from_dict 方法来处理

        # 校验类型
        assert d["__name__"] == cls.__name__, (
            f"the file belongs to {d['__name__']}, not {cls.__name__}"
        )

        return cls.from_dict(d, *args, **kwargs)

    def to_file(self, path: str) -> None:
        """ Write the object to a file (either .npy or .json)

        :param path: path of the file
        :type path: string
        """
        if os.path.dirname(path) != "" and not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))
        d = self.to_dict()
        d["__name__"] = self.__class__.__name__
        if path.endswith(".json"):
            with open(path, "w") as f:
                json.dump(d, f, cls=NumpyEncoder, indent=4)
        elif path.endswith(".npy"):
            np.save(path, d)