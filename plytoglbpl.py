#!/usr/bin/env python3
"""
简化版PLY转GLB转换器
专门处理3D Gaussian Splatting的标准格式
实现了SPZ2压缩算法，提高旋转数据精度
"""
import gzip
import numpy as np
import struct
import json
import os
import shutil
from pathlib import Path


def transform_positions_rdf_to_rub(positions):
    """
    将位置从RDF坐标系统转换为RUB坐标系统
    RDF: Right-handed, Down, Forward (Y向下为正)
    RUB: Right-handed, Up, Backward (Y向上为正, Z向后为正)
    转换矩阵:
    [1  0  0]
    [0 -1  0]  # Y轴翻转
    [0  0 -1]  # Z轴翻转
    """
    transformed = positions.copy()
    transformed[:, 1] *= -1  # 翻转Y轴
    transformed[:, 2] *= -1  # 翻转Z轴
    return transformed


def transform_rotations_rdf_to_rub(rotations):
    """
    将四元数从RDF坐标系统转换为RUB坐标系统
    旋转四元数也需要相应转换
    """
    transformed = rotations.copy()
    # 对于四元数 [x, y, z, w]，在坐标轴翻转时的转换
    # 当Y和Z轴翻转时，四元数的x分量不变，y和z分量需要翻转
    transformed[:, 1] *= -1  # 翻转Y分量
    transformed[:, 2] *= -1  # 翻转Z分量
    return transformed


def encode_spz2_rotation(quat, version=3):
    """
    实现SPZ旋转压缩算法，支持版本2和3
    参数:
        quat: 四元数 [x, y, z, w] float32
        version: 版本号 (2或3)
    返回:
        压缩后的二进制数据
    """
    if version == 2:
        # 版本2：使用x,y,z分量，w可推导，每个分量8位有符号整数
        # 将[-1.0, 1.0]映射到[-127, 127]
        x = int(np.clip(quat[0], -1.0, 1.0) * 127)
        y = int(np.clip(quat[1], -1.0, 1.0) * 127)
        z = int(np.clip(quat[2], -1.0, 1.0) * 127)
        # 返回3个字节的二进制数据
        return struct.pack('<bbb', x, y, z)
    elif version == 3:
        # 版本3：使用最小的三个分量，最大分量索引2位，其他分量10位有符号整数
        # 找到绝对值最大的分量
        abs_quat = np.abs(quat)
        max_idx = np.argmax(abs_quat)
        max_val = quat[max_idx]
        
        # 计算其他三个分量（除以最大分量）
        other_vals = []
        for j in range(4):
            if j != max_idx:
                other_vals.append(quat[j] / max_val)
        
        # 将其他三个分量压缩到10位整数 (-1.0到1.0映射到0到1023)
        compressed = []
        for val in other_vals:
            # 确保在[-1.0, 1.0]范围内
            clamped = np.clip(val, -1.0, 1.0)
            # 映射到[0, 1023]
            int_val = int((clamped + 1.0) * 511.5)
            compressed.append(int_val & 0x3FF)  # 确保10位
        
        # 打包旋转数据：max_idx(2位) + compressed[0](10位) + compressed[1](10位) + compressed[2](10位) = 32位
        packed = (max_idx & 0x3)  # 2位索引
        packed |= (compressed[0] << 2)  # 10位第一个分量
        packed |= (compressed[1] << 12)  # 10位第二个分量
        packed |= (compressed[2] << 22)  # 10位第三个分量
        
        # 返回4个字节的二进制数据
        return struct.pack('<I', packed)
    else:
        raise ValueError(f"不支持的旋转版本: {version}")
import numpy as np

def quantize_positions(positions, fractional_bits=12):
    """
    对PLY的3D坐标进行SPZ格式的Position编码（24位有符号定点数）
    
    Args:
        positions (np.ndarray): 输入坐标，形状为(N, 3) 或 (N×3,)，float32类型
        fractional_bits (int): 定点数小数位（默认12，对应0.25mm分辨率）
    
    Returns:
        bytes: 编码后的二进制数据（每个坐标占3字节，总长度=N×3×3字节）
    """
    # 1. 输入格式校验与归一化
    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim == 1:
        assert len(positions) % 3 == 0, "输入长度必须是3的倍数"
        positions = positions.reshape(-1, 3)
    assert positions.ndim == 2 and positions.shape[1] == 3, "输入形状必须为(N, 3)"
    
    # 2. 坐标系统转换（RDF → RUB：Y/Z轴翻转）
    flip_p = np.array([1.0, -1.0, -1.0], dtype=np.float32)
    positions_converted = positions * flip_p  # 广播运算，逐轴翻转
    #positions_converted = positions 
    # 3. 计算定点数缩放因子
    scale = 1 << fractional_bits  # 2^fractional_bits
    
    # 4. 转为32位有符号整数（四舍五入）
    fixed_32 = np.round(positions_converted * scale).astype(np.int32)
    
    # 5. 打包为24位小端序二进制（取低24位，3字节/坐标）
    packed_bytes = b""
    for coord in fixed_32.flatten():
        # 取低24位（防止整数溢出）
        coord_24bit = coord & 0xFFFFFF  # 0xFFFFFF = 2^24 - 1
        # 小端序打包为3字节
        packed_bytes += bytes([
            coord_24bit & 0xFF,        # 第1字节（低8位）
            (coord_24bit >> 8) & 0xFF, # 第2字节（中8位）
            (coord_24bit >> 16) & 0xFF # 第3字节（高8位）
        ])
    
    return packed_bytes
    
import numpy as np

def quantize_scales(scales):
    """
    对PLY的3D高斯缩放因子（Scales）进行SPZ格式的编码（8位无符号整数量化）
    
    Args:
        scales (np.ndarray): 输入缩放因子，形状为(N, 3) 或 (N×3,)，float32类型（对数空间值）
    
    Returns:
        bytes: 编码后的二进制数据（每个缩放分量占1字节，总长度=N×3字节）
    """
    # 1. 输入格式校验与归一化
    scales = np.asarray(scales, dtype=np.float32)
    if scales.ndim == 1:
        assert len(scales) % 3 == 0, "输入长度必须是3的倍数（每个高斯点3个缩放分量）"
        scales = scales.reshape(-1, 3)
    assert scales.ndim == 2 and scales.shape[1] == 3, "输入形状必须为(N, 3)"
    
    # 2. 数值映射：偏移+缩放（对齐C++逻辑 (scale + 10.0f) * 16.0f）
    scales_mapped = (scales + 10.0) * 16.0
    
    # 3. 四舍五入 + 范围截断（0~255），转为uint8
    # np.round：四舍五入；np.clip：截断到0~255；astype(np.uint8)：转为8位无符号整数
    scales_8bit = np.round(scales_mapped).clip(0, 255).astype(np.uint8)
    
    # 4. 展平并打包为二进制字节流（顺序：sx1, sy1, sz1, sx2, sy2, sz2, ...）
    packed_bytes = scales_8bit.flatten().tobytes()
    
    return packed_bytes

import numpy as np

def quantize_rotations_v3(rotations):
    """
    对PLY的旋转四元数进行SPZ V3版本编码（存储最小的三个分量，10位/分量 + 2位索引）
    
    Args:
        rotations (np.ndarray): 输入旋转四元数，形状为(N, 4) 或 (N×4,)，float32类型（归一化的x,y,z,w）
    
    Returns:
        bytes: 编码后的二进制数据（每个四元数占4字节，总长度=N×4字节）
    """
    # 常量定义（对齐C++逻辑）
    SQRT1_2 = 1.0 / np.sqrt(2)  # 0.7071067811865475
    MAX_MAG = (1 << 9) - 1      # 9位幅值的最大值：511

    # 1. 输入格式校验与归一化
    rotations = np.asarray(rotations, dtype=np.float32)
    if rotations.ndim == 1:
        assert len(rotations) % 4 == 0, "输入长度必须是4的倍数（每个旋转四元数4个分量）"
        rotations = rotations.reshape(-1, 4)
    assert rotations.ndim == 2 and rotations.shape[1] == 4, "输入形状必须为(N, 4)"
    N = rotations.shape[0]

    # 2. 四元数归一化（确保单位长度，对齐原库normalized函数）
    norms = np.linalg.norm(rotations, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)  # 避免除零
    rotations_norm = rotations / norms

    # 3. 坐标系统翻转（默认从PLY的RDF转SPZ的RUB，flipQ=[1, -1, -1]，仅x/y/z翻转）
    # 注：若需自定义坐标转换，可修改flipQ参数，此处对齐原库默认逻辑
    flipQ = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)  # w分量不翻转
    #rotations_flipped = rotations_norm * flipQ
    rotations_flipped = rotations_norm 
    # 4. 逐四元数编码
    packed_uint32 = np.zeros(N, dtype=np.uint32)  # 每个四元数打包为32位无符号整数
    for i in range(N):
        q = rotations_flipped[i]  # 当前四元数 (x,y,z,w)

        # 4.1 找到绝对值最大的分量索引（iLargest: 0=x,1=y,2=z,3=w）
        abs_q = np.abs(q)
        iLargest = np.argmax(abs_q)

        # 4.2 确保最大分量为正（negate标记：1=需要翻转符号，0=不需要）
        negate = 1 if q[iLargest] < 0 else 0
        if negate:
            q = -q  # 翻转整个四元数符号

        # 4.3 提取除最大分量外的三个最小分量，并按x→y→z→w顺序排序
        # 例如：iLargest=3(w) → 保留[x,y,z]；iLargest=1(y) → 保留[x,z,w]
        min_indices = [idx for idx in range(4) if idx != iLargest]
        q_min = q[min_indices]

        # 4.4 对每个最小分量编码：符号位 + 9位幅值
        comp = iLargest  # 初始值：2位索引
        for q_val in q_min:
            # 符号位：(q_val < 0) 异或 negate（原库逻辑）
            negbit = 1 if (q_val < 0) ^ negate else 0
            # 幅值量化：round(|q_val| / √2 * MAX_MAG)，并限制范围0~511
            mag = np.round(np.abs(q_val) / SQRT1_2 * MAX_MAG).clip(0, MAX_MAG).astype(np.uint32)
            # 拼接：10位 = 符号位(1) + 幅值(9)
            ten_bit = (negbit << 9) | mag
            # 左移并拼接到32位整数中（2位索引 + 10*3位分量 = 32位）
            comp = (comp << 10) | ten_bit

        # 4.5 存储打包后的32位整数
        packed_uint32[i] = comp

    # 5. 转换为小端序二进制字节流（对齐原库little-endian逻辑）
    packed_bytes = packed_uint32.tobytes(order='C')  # C顺序=小端序

    return packed_bytes


def quantize_alphas(alphas):
    """透明度量化：Sigmoid激活 → uint8"""
    # Sigmoid激活
    sigmoid = 1 / (1 + np.exp(-alphas))
    # 映射到[0,255]
    quant_alpha = np.round(sigmoid * 255).astype(np.uint8)
    return quant_alpha
import numpy as np

def quantize_colors(colors):
    """
    对PLY的颜色分量（SH DC）进行SPZ格式编码（8位无符号整数）
    
    Args:
        colors (np.ndarray): 输入颜色数据，形状为(N, 3) 或 (N×3,)，float32类型（RGB分量，范围[-1, 1]）
    
    Returns:
        bytes: 编码后的二进制数据（每个颜色占3字节，总长度=N×3字节）
    """
    # 常量定义（严格对齐C++原库）
    COLOR_SCALE = 0.15  # 原库固定缩放因子
    OFFSET = 0.5 * 255.0  # 偏移量，将值域映射到0~255
    MAX_UINT8 = 255  # 8位无符号整数最大值

    # 1. 输入格式校验与标准化
    colors = np.asarray(colors, dtype=np.float32)
    if colors.ndim == 1:
        assert len(colors) % 3 == 0, "输入长度必须是3的倍数（每个颜色3个分量：R/G/B）"
        colors = colors.reshape(-1, 3)
    assert colors.ndim == 2 and colors.shape[1] == 3, "输入形状必须为(N, 3)"

    # 2. 颜色缩放 + 偏移（对齐原库公式）
    scaled_colors = colors * (COLOR_SCALE * MAX_UINT8) + OFFSET

    # 3. 四舍五入 + 范围钳制（确保0~255）
    # 原库使用std::round + std::clamp，此处对齐该逻辑
    quantized = np.round(scaled_colors).clip(0, MAX_UINT8).astype(np.uint8)

    # 4. 转换为二进制字节流（按R→G→B顺序，小端序，与原库一致）
    packed_bytes = quantized.tobytes(order='C')  # C顺序=连续存储，对齐原库二进制格式

    return packed_bytes





def quantize_sh(sh_coeffs, sh_degree):
    """球谐系数量化：按度数分配精度 → uint8"""
    if sh_degree == 0:
        return np.array([], dtype=np.uint8)
    # 0阶系数（DC）：5位精度，1-3阶：4位精度
    coeff_count = {1:9, 2:24, 3:45}[sh_degree]
    sh_coeffs = sh_coeffs.reshape(-1, coeff_count, 3)
    quant_sh = []
    for point_sh in sh_coeffs:
        for i, coeff in enumerate(point_sh):
            if i == 0:  # 0阶
                scale = 2**5 - 1  # 5位 → 31
            else:  # 1-3阶
                scale = 2**4 - 1  # 4位 → 15
            # 归一化到[-1,1] → [0, scale]
            norm_coeff = (coeff + 1) / 2 * scale
            norm_coeff = np.clip(norm_coeff, 0, scale)
            quant_sh.extend(np.round(norm_coeff).astype(np.uint8))
    return np.array(quant_sh, dtype=np.uint8)
def encode_spz2(positions, colors, scales, rotations, version=3, sh_degree=0, fractional_bits=12, antialiasing=False):
    """
    实现完整的SPZ压缩算法，符合最新格式规范
    按照SPZ标准的结构化分阶段流程：
    1. 元数据封装
    2. 坐标系统转换（已在调用前完成）
    3. 属性量化编码
    4. 数据按固定顺序打包
    5. gzip压缩（在调用此函数后执行）
    
    参数:
        positions: 位置数据 (N, 3) float32
        colors: 颜色数据 (N, 4) uint8 [RGBA]
        scales: 缩放数据 (N, 3) float32
        rotations: 旋转四元数 (N, 4) float32 [x, y, z, w]
        version: 版本号 (2或3)
        sh_degree: 球谐函数度数 (0-3)
        fractional_bits: 位置固定点编码的小数位数
        antialiasing: 是否启用抗锯齿
    返回:
        压缩后的二进制数据 (gzip压缩)
    """
    binary_data = bytearray()
    
    # 1. 元数据封装：写入头部信息
    # magic: 0x5053474e (NGSP) - 小端字节序
    binary_data.extend(struct.pack('<I', 0x5053474e))
    
    # version - 小端字节序
    binary_data.extend(struct.pack('<I', version))
    
    # numPoints - 小端字节序
    num_points = len(positions)
    binary_data.extend(struct.pack('<I', num_points))
    
    # shDegree - 小端字节序
    binary_data.extend(struct.pack('<B', sh_degree))
    
    # fractionalBits - 小端字节序
    binary_data.extend(struct.pack('<B', fractional_bits))
    
    # flags - 小端字节序
    flags = 0x1 if antialiasing else 0x0
    binary_data.extend(struct.pack('<B', flags))
    
    # reserved - 小端字节序
    binary_data.extend(struct.pack('<B', 0x0))
    
    # 2. 坐标系统转换：此步骤应在调用此函数之前完成
    # 在convert_ply_to_glb函数中已完成从RDF到RUB的转换
    
    # 3. 属性量化编码 + 4. 数据按固定顺序打包
    # 按照SPZ标准顺序编码数据: 头部→positions→scales→rotations→alphas→colors→sh
    
    # 3.1 编码位置数据 (positions)
    # 将位置转换为24位固定点有符号整数，使用小端字节序
    scale = 2 ** fractional_bits
    binary_data.extend(quantize_positions(positions,fractional_bits))
    # for pos in positions:
    #     x = int(np.clip(pos[0] * scale, -2**23, 2**23 - 1))
    #     y = int(np.clip(pos[1] * scale, -2**23, 2**23 - 1))
    #     z = int(np.clip(pos[2] * scale, -2**23, 2**23 - 1))
        
    #     # 写入24位整数（小端）
    #     binary_data.extend(x.to_bytes(3, byteorder='little', signed=True))
    #     binary_data.extend(y.to_bytes(3, byteorder='little', signed=True))
    #     binary_data.extend(z.to_bytes(3, byteorder='little', signed=True))
    
    # 3.2 编码缩放数据 (scales)
    # 使用8位对数编码：scale = 2^(val/127 - 1)，使用小端字节序
   
    # for scale in scales:
    #     # 将缩放值映射到[0, 255]范围
    #     scale_x = int(np.clip((np.log2(max(scale[0], 1e-6)) + 1) * 127, 0, 255))
    #     scale_y = int(np.clip((np.log2(max(scale[1], 1e-6)) + 1) * 127, 0, 255))
    #     scale_z = int(np.clip((np.log2(max(scale[2], 1e-6)) + 1) * 127, 0, 255))
        
    #     binary_data.extend(struct.pack('<BBB', scale_x, scale_y, scale_z))
    
    # 3.3 编码旋转数据 (rotations)
   
    # for rot in rotations:
    #     # 确保四元数是单位四元数
    #     rot_norm = np.linalg.norm(rot)
    #     rot_normalized = rot / rot_norm
        
    #     # 根据版本编码旋转
    #     rotation_data = encode_spz2_rotation(rot_normalized, version)
    #     binary_data.extend(rotation_data)
    
    # 3.4 编码透明度数据 (alphas)
    
    for color in colors:
        #alpha = color[3]  # 从RGBA中提取alpha
        alpha=quantize_alphas(color[3])
        binary_data.extend(struct.pack('<B', alpha))
    
    # 3.5 编码颜色数据 (colors)
    for color in colors:
        #r, g, b = color[:3]  # 只取RGB
        # 量化颜色
        r, g, b = quantize_colors(color[:3])
        binary_data.extend(struct.pack('<BBB', r, g, b))
    
    # 3.6 编码球谐函数系数（如果需要）(sh)
    # 量化球谐函数系数
    binary_data.extend(quantize_scales(scales))
    binary_data.extend(quantize_rotations_v3(rotations))  
    if sh_degree > 0:
        # 对于简化实现，我们不处理球谐函数，只写入0
        # 实际应用中，这里需要根据sh_degree编码真实的球谐函数系数
        if sh_degree == 1:
            coeff_count = 9  # 3个通道 × 3个系数
        elif sh_degree == 2:
            coeff_count = 24  # 3个通道 × 8个系数
        elif sh_degree == 3:
            coeff_count = 45  # 3个通道 × 15个系数
        else:
            coeff_count = 0
        
        # 写入全0系数
        binary_data.extend(b'\x00' * (num_points * coeff_count))
    
    # 5. gzip压缩将在调用此函数后执行
    # 返回未压缩的二进制数据，由调用者负责压缩
    return binary_data


def convert_ply_to_glb(ply_path: str, output_path: str = None, compress: bool = True):
    """
    将3DGS PLY文件转换为GLB格式
    参数:
        ply_path: 输入PLY文件路径
        output_path: 输出GLB文件路径，如果不提供则使用输入文件名(替换扩展名)
        compress: 是否使用SPZ2压缩
    返回:
        转换是否成功
    """
    print(f"正在转换: {ply_path}")
    
    # 设置输出路径
    if output_path is None:
        input_path = Path(ply_path)
        output_path = input_path.with_suffix('.glb')
    
    # 读取PLY文件
    with open(ply_path, 'rb') as f:
        # 解析头部
        lines = []
        while True:
            line = f.readline().decode('ascii', errors='ignore')
            lines.append(line)
            if 'end_header' in line:
                break
        
        # 获取顶点数量
        vertex_count = 0
        for line in lines:
            if line.startswith('element vertex'):
                vertex_count = int(line.split()[-1])
                break
        
        if vertex_count == 0:
            print("错误: 无法找到顶点数据")
            return False
        
        print(f"找到 {vertex_count} 个高斯点")
        
        
        
        # 3DGS标准格式: x,y,z, nx,ny,nz, f_dc_0,f_dc_1,f_dc_2, opacity, scale_0,scale_1,scale_2, rot_0,rot_1,rot_2,rot_3
        dtype = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
            ('opacity', 'f4'),
            ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
            ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
        ]
        
        # 移动文件指针到二进制数据开始位置
        f.seek(sum(len(line.encode('ascii')) for line in lines))
        
        data = np.fromfile(f, dtype=dtype, count=vertex_count)
        
        if len(data) != vertex_count:
            print(f"警告: 读取的数据数量不匹配")
            return False
    
    # 提取数据 - 从PLY文件获取原始坐标（通常是RDF坐标系统）
    positions = np.column_stack([data['x'], data['z']*-1, data['y']]).astype(np.float32)
    
    # 2. 坐标系统转换：从RDF到RUB
    # positions = transform_positions_rdf_to_rub(positions)
    
    
    
    # 颜色数据 (从球谐系数转换)
    # colors = np.column_stack([
    #     np.clip(data['f_dc_0'] * 0.5 + 0.5, 0, 1) * 255,  # R
    #     np.clip(data['f_dc_1'] * 0.5 + 0.5, 0, 1) * 255,  # G
    #     np.clip(data['f_dc_2'] * 0.5 + 0.5, 0, 1) * 255,  # B
    #     np.clip(data['opacity'], 0, 1) * 255  # A
    # ]).astype(np.uint8)
    colors = np.column_stack([
        data['f_dc_0'], data['f_dc_1'], data['f_dc_2'], data['opacity']
    ])
    scales = np.column_stack([data['scale_0'], data['scale_1'], data['scale_2']]).astype(np.float32)
    
    # PLY文件中的旋转顺序是 (rot_0, rot_1, rot_2, rot_3)，需要确认是否是 (x, y, z, w) 顺序
    # 根据3DGS标准，通常是 (x, y, z, w) 顺序
    rotations = np.column_stack([data['rot_1'], data['rot_2'], data['rot_3'], data['rot_0']]).astype(np.float32)
    
    # 2. 坐标系统转换：从RDF到RUB
    # rotations = transform_rotations_rdf_to_rub(rotations)
    
    # 修复：对旋转四元数进行归一化，确保它们是有效的单位四元数
    # 这有助于避免压缩过程中的数值问题
    # rot_norms = np.linalg.norm(rotations, axis=1, keepdims=True)
    # rotations = rotations / rot_norms
    
    # 压缩
    def pad_data(data, alignment=4):
        padding = (alignment - (len(data) % alignment)) % alignment
        return data + b' ' * padding
    
    binary_data = bytearray()
    if compress:
        print("正在使用SPZ2压缩数据...")
        binary_data = encode_spz2(positions, colors, scales, rotations)
        binary_data_padded = pad_data(binary_data)
        # 5. gzip压缩：按照SPZ标准流程的最后一步
        compressed_data = gzip.compress(binary_data_padded)
    else:
        # 不压缩，使用原始格式
        binary_data.extend(positions.tobytes())
        binary_data.extend(colors.tobytes())
        binary_data.extend(scales.tobytes())
        binary_data.extend(rotations.tobytes())
    
    # 创建glTF结构 - 根据用户提供的结构进行调整
    gltf = {
        "asset": {
            "generator": "jky",  # 与用户提供的结构保持一致
            "version": "2.0"
        },
        "extensionsUsed": [
            "KHR_gaussian_splatting",
            "KHR_gaussian_splatting_compression_spz_2",
            "KHR_materials_unlit"
        ],
        "extensionsRequired": [
            "KHR_gaussian_splatting",
            "KHR_gaussian_splatting_compression_spz_2"
        ],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "extensions": {
                    "KHR_gaussian_splatting": {
                        "extensions": {
                            "KHR_gaussian_splatting_compression_spz_2": {
                                "bufferView": 0
                            }
                        }
                    }
                },
                "attributes": {
                    "POSITION": 0,
                    "COLOR_0": 1,
                    "_SCALE": 2,
                    "_ROTATION": 3
                },
                "material": 0,
                "mode": 0
            }]
        }],
        "materials": [{
            "extensions": {
                "KHR_materials_unlit": {}
            },
            "emissiveFactor": [0.0, 0.0, 0.0],  # 添加默认emissiveFactor
            "alphaMode": "OPAQUE",  # 添加alphaMode
            "doubleSided": False  # 添加doubleSided
        }],
        "accessors": [
            {  # POSITION
                # "bufferView": 0,  # 添加bufferView引用
                # "byteOffset": 4 + 4,  # SPZ2头部占用8字节，position数据从第9字节开始
                "componentType": 5126,  # FLOAT
                "count": vertex_count,
                "type": "VEC3",
                "max": [1.0, 1.0, 1.0],  # 与用户提供的结构保持一致
                "min": [-1.0, -1.0, -1.0]  # 与用户提供的结构保持一致
            },
            {  # COLOR_0
                # "bufferView": 0,  # 添加bufferView引用
                # "byteOffset": 4 + 4 + vertex_count * 12 + vertex_count * 12 + vertex_count * 4,  # 位置+缩放+旋转后
                "componentType": 5121,  # UNSIGNED_BYTE
                "count": vertex_count,
                "type": "VEC4"
            },
            {  # _SCALE
                # "bufferView": 0,  # 添加bufferView引用
                # "byteOffset": 4 + 4 + vertex_count * 12,  # 位置数据后
                "componentType": 5126,  # FLOAT
                "count": vertex_count,
                "type": "VEC3"
            },
            {  # _ROTATION
                # "bufferView": 0,  # 添加bufferView引用
                # "byteOffset": 4 + 4 + vertex_count * 12 + vertex_count * 12,  # 位置+缩放后
                "componentType": 5126,  # FLOAT
                "count": vertex_count,
                "type": "VEC4"
            }
        ],
        "bufferViews": [{
            "buffer": 0,
            "byteOffset": 0,
            "byteLength": len(compressed_data)
        }],
        "buffers": [{
            "byteLength": len(compressed_data)
        }]
    }
    
    # 写入GLB文件
    gltf_json = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    
    # 对齐填充
  
    
    gltf_json_padded = pad_data(gltf_json)
    
    # 计算GLB大小
    total_size = 12 + 8 + len(gltf_json_padded) + 8 + len(compressed_data)
    
    # 写入文件
    with open(output_path, 'wb') as f:
        # GLB头部
        f.write(struct.pack('<4sII', b'glTF', 2, total_size))
        
        # JSON块
        f.write(struct.pack('<I4s', len(gltf_json_padded), b'JSON'))
        f.write(gltf_json_padded)
        
        # 二进制块
        f.write(struct.pack('<I4s', len(compressed_data), b'BIN\x00'))
        f.write(compressed_data)
    
    print(f"转换完成: {output_path}")
    print(f"总大小: {total_size} 字节")
    return True


def process_fileJson(input_path, output_dir):
    input_path = Path(input_path)
    output_file = output_dir 
    
    if input_path.suffix.lower() == '.json':
        # 处理JSON文件
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 修改extensions
            if 'extensions' not in data:
                data['extensions'] = {}
            
            # 设置3DTILES_content_gltf扩展
            data['extensions']['3DTILES_content_gltf'] = {
                "extensionsRequired": [
                    "KHR_gaussian_splatting",
                    "KHR_gaussian_splatting_compression_spz_2"
                ],
                "extensionsUsed": [
                    "KHR_gaussian_splatting",
                    "KHR_gaussian_splatting_compression_spz_2"
                ]
            }
            
            # 添加全局extensionsRequired和extensionsUsed
            if 'extensionsRequired' not in data:
                data['extensionsRequired'] = []
            if 'extensionsUsed' not in data:
                data['extensionsUsed'] = []
            
            # 添加3DTILES_content_gltf到全局extensionsRequired和extensionsUsed
            if "3DTILES_content_gltf" not in data['extensionsRequired']:
                data['extensionsRequired'].append("3DTILES_content_gltf")
            if "3DTILES_content_gltf" not in data['extensionsUsed']:
                data['extensionsUsed'].append("3DTILES_content_gltf")
            
            # 将JSON转换为字符串并替换.ply为.glb
            json_str = json.dumps(data, indent=2)
            json_str = json_str.replace('.ply', '.glb')
            
            # 写入输出文件
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(json_str)
            
            print(f"处理JSON文件: {input_path} -> {output_file}")
        except Exception as e:
            print(f"处理JSON文件失败: {input_path}, 错误: {e}")
            # 失败时回退到复制原始文件
            shutil.copy2(str(input_path), str(output_file))
    else:
        # 非JSON文件，直接复制
        shutil.copy2(str(input_path), str(output_file))
        print(f"复制文件: {input_path} -> {output_file}")

def process_file(input_path: str, output_dir: str, compress: bool = True):
    """
    处理单个文件：如果是PLY则转换为GLB，否则复制
    参数:
        input_path: 输入文件路径
        output_dir: 输出目录路径
        compress: 是否使用SPZ2压缩
    返回:
        处理是否成功
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    
    # 确保输出目录存在
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if input_path.suffix.lower() == '.ply':
        # 是PLY文件，转换为GLB
        output_file = output_dir / input_path.with_suffix('.glb').name
        return convert_ply_to_glb(str(input_path), str(output_file), compress)
    else:
        # 不是PLY文件，直接复制
        output_file = output_dir / input_path.name
        process_fileJson(str(input_path), str(output_file))
        # shutil.copy2(str(input_path), str(output_file))
        # print(f"复制文件: {input_path} -> {output_file}")
        return True

def batch_process(input_path: str, output_path: str, compress: bool = True):
    """
    批量处理文件或目录：如果是文件则处理单个文件，如果是目录则遍历所有文件
    参数:
        input_path: 输入文件或目录路径
        output_path: 输出目录路径
        compress: 是否使用SPZ2压缩
    返回:
        处理是否成功
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    if not input_path.exists():
        print(f"错误: 输入路径不存在 - {input_path}")
        return False
    
    if input_path.is_file():
        # 处理单个文件
        return process_file(str(input_path), str(output_path), compress)
    elif input_path.is_dir():
        # 遍历目录
        for root, dirs, files in os.walk(input_path):
            for file in files:
                # 构建输入文件路径
                input_file = Path(root) / file
                
                # 构建相对路径（保持目录结构）
                relative_path = Path(root).relative_to(input_path)
                
                # 构建输出目录路径
                output_dir = output_path / relative_path
                
                # 处理文件
                process_file(str(input_file), str(output_dir), compress)
        return True
    else:
        print(f"错误: 输入路径既不是文件也不是目录 - {input_path}")
        return False

if __name__ == "__main__":
    # 示例使用 - 批量处理
    input_path = r"E:\yantaiDATA\文博苑高斯3dtils\Data"
    output_path = r"E:\yantaiDATA\result"
    # input_path = r"C:\Users\Administrator\Desktop\3dtiles"
    # output_path = r"C:\Users\Administrator\Desktop\3dtiles_converted"
    
    success = batch_process(input_path, output_path, compress=True)
    
    if success:
        print("✅ 批量处理完成!")
    else:
        print("❌ 批量处理失败!")
