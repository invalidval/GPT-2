"""纯 Python 标准库 TensorBoard events.out.tfevents.* 标量读取器。

无需安装 tensorboard / tensorflow / protobuf，避免容器内系统 tensorboard 插件冲突
与代理拦截 gRPC 的问题。支持读取 Summary.Value 的 simple_value (float32) 与
TensorProto (DT_FLOAT / DT_DOUBLE / DT_INT64) 标量。
"""

import glob
import os
import struct
from typing import Dict, List, Tuple


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint overflow")
    raise EOFError("truncated varint")


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"unsupported wire_type: {wire_type}")


def _parse_tensor_scalar(buf: bytes):
    """解析 TensorProto 中的标量数值（兼容 PyTorch/TF 2.x 新版标量格式）。"""
    pos = 0
    n = len(buf)
    dtype = 0
    tensor_content = None
    float_val = None
    double_val = None
    int_val = None
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x07
        if field_num == 1 and wire_type == 0:
            dtype, pos = _read_varint(buf, pos)
        elif field_num == 4 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            tensor_content = buf[pos : pos + length]
            pos += length
        elif field_num == 5:
            if wire_type == 5:
                float_val = struct.unpack_from("<f", buf, pos)[0]
                pos += 4
            elif wire_type == 2:
                length, pos = _read_varint(buf, pos)
                if length >= 4:
                    float_val = struct.unpack_from("<f", buf, pos)[0]
                pos += length
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_num == 6:
            if wire_type == 1:
                double_val = struct.unpack_from("<d", buf, pos)[0]
                pos += 8
            elif wire_type == 2:
                length, pos = _read_varint(buf, pos)
                if length >= 8:
                    double_val = struct.unpack_from("<d", buf, pos)[0]
                pos += length
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_num == 7 and wire_type == 0:
            int_val, pos = _read_varint(buf, pos)
        else:
            pos = _skip_field(buf, pos, wire_type)

    if float_val is not None:
        return float(float_val)
    if double_val is not None:
        return float(double_val)
    if tensor_content:
        # TF DataType: 1=DT_FLOAT, 2=DT_DOUBLE, 3=DT_INT32, 9=DT_INT64
        if dtype == 1 and len(tensor_content) >= 4:
            return float(struct.unpack_from("<f", tensor_content, 0)[0])
        if dtype == 2 and len(tensor_content) >= 8:
            return float(struct.unpack_from("<d", tensor_content, 0)[0])
        if dtype == 3 and len(tensor_content) >= 4:
            return float(struct.unpack_from("<i", tensor_content, 0)[0])
        if dtype == 9 and len(tensor_content) >= 8:
            return float(struct.unpack_from("<q", tensor_content, 0)[0])
    if int_val is not None:
        return float(int_val)
    return None


def _parse_summary_value(buf: bytes):
    """解析 Summary.Value -> (tag, float_value) 或 None。"""
    pos = 0
    n = len(buf)
    tag = None
    value = None
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x07
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            tag = buf[pos : pos + length].decode("utf-8", errors="replace")
            pos += length
        elif field_num == 2 and wire_type == 5:
            value = float(struct.unpack_from("<f", buf, pos)[0])
            pos += 4
        elif field_num == 8 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            sub = buf[pos : pos + length]
            pos += length
            parsed = _parse_tensor_scalar(sub)
            if parsed is not None:
                value = parsed
        else:
            pos = _skip_field(buf, pos, wire_type)
    if tag is not None and value is not None:
        return tag, value
    return None


def _parse_event(buf: bytes):
    """解析 Event -> (wall_time, step, [(tag, val), ...])。"""
    pos = 0
    n = len(buf)
    wall_time = 0.0
    step = 0
    scalars = []
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x07
        if field_num == 1 and wire_type == 1:
            wall_time = struct.unpack_from("<d", buf, pos)[0]
            pos += 8
        elif field_num == 2 and wire_type == 0:
            raw_step, pos = _read_varint(buf, pos)
            # int64 补码处理
            step = raw_step - (1 << 64) if raw_step >= (1 << 63) else raw_step
        elif field_num == 5 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            summary_buf = buf[pos : pos + length]
            pos += length
            spos = 0
            sn = len(summary_buf)
            while spos < sn:
                skey, spos = _read_varint(summary_buf, spos)
                sfield = skey >> 3
                swire = skey & 0x07
                if sfield == 1 and swire == 2:
                    vlen, spos = _read_varint(summary_buf, spos)
                    item = _parse_summary_value(summary_buf[spos : spos + vlen])
                    spos += vlen
                    if item is not None:
                        scalars.append(item)
                else:
                    spos = _skip_field(summary_buf, spos, swire)
        else:
            pos = _skip_field(buf, pos, wire_type)
    return wall_time, step, scalars


def read_event_file(filepath: str) -> Dict[str, List[Dict[str, float]]]:
    """读取单个 events.out.tfevents.* 文件，返回 {tag: [{step, value, wall_time}, ...]}。

    正在写入的末尾残缺记录会被安全忽略，不会抛错。
    """
    result: Dict[str, List[Dict[str, float]]] = {}
    try:
        with open(filepath, "rb") as f:
            while True:
                header = f.read(12)
                if len(header) < 12:
                    break
                data_len = struct.unpack("<Q", header[:8])[0]
                if data_len > 64 * 1024 * 1024:
                    break
                payload = f.read(data_len)
                if len(payload) < data_len:
                    break
                footer = f.read(4)
                if len(footer) < 4:
                    break
                try:
                    wall_time, step, scalars = _parse_event(payload)
                except (ValueError, EOFError, struct.error):
                    continue
                for tag, val in scalars:
                    if val != val:  # 过滤 NaN 以保证 JSON 合法
                        continue
                    result.setdefault(tag, []).append(
                        {"step": int(step), "value": float(val), "wall_time": round(wall_time, 2)}
                    )
    except OSError:
        return result
    return result


def read_event_dir(run_dir: str) -> Dict[str, List[Dict[str, float]]]:
    """读取目录下所有 tfevents 文件并按 step 合并排序。"""
    files = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
    merged: Dict[str, Dict[int, Dict[str, float]]] = {}
    for fp in files:
        data = read_event_file(fp)
        for tag, points in data.items():
            bucket = merged.setdefault(tag, {})
            for pt in points:
                bucket[pt["step"]] = pt
    out: Dict[str, List[Dict[str, float]]] = {}
    for tag, bucket in merged.items():
        out[tag] = [bucket[s] for s in sorted(bucket.keys())]
    return out
