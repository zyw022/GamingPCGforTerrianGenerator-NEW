"""
图片处理模块
用于提取黑色区域边界并进行河岸自然化处理
"""

import cv2
import numpy as np
from tkinter import messagebox
import random


class PictureProcessor:
    """图片处理器类"""
    
    def __init__(self, bank_processor):
        """
        初始化图片处理器
        
        Args:
            bank_processor: 河岸处理器实例
        """
        self.bank_processor = bank_processor
        self.black_threshold = 50  # 黑色阈值
        self.min_area = 100  # 最小面积阈值
    
    def extract_river_boundaries(self, drawing_image):
        """
        从finish_drawing_mode获取的图像中提取黑色河流区域的边界
        
        Args:
            drawing_image: finish_drawing_mode函数返回的图像（OpenCV格式，BGR）
            
        Returns:
            tuple: (upper_boundary, center_line, lower_boundary)
                - upper_boundary: 上边界点数组 [(x1, y1), (x2, y2), ...]
                - center_line: 中心线点数组 [(x1, y1), (x2, y2), ...]
                - lower_boundary: 下边界点数组 [(x1, y1), (x2, y2), ...]
            如果提取失败，返回 (None, None, None)
        
        算法原理（高效版本）：
            1. 提取黑色区域的外轮廓
            2. 使用距离变换快速提取中心线（脊线）
            3. 简化并排序中心线点
            4. 基于中心线将轮廓分成两侧（向量化计算）
        """
        if drawing_image is None:
            print("错误：输入图像为None")
            return None, None, None
        
        try:
            print(f"[调试] 输入图像尺寸: {drawing_image.shape}")
            
            # ============================================================
            # 步骤1: 图像预处理
            # ============================================================
            gray = cv2.cvtColor(drawing_image, cv2.COLOR_BGR2GRAY)
            print(f"[调试] 灰度图像值范围: {gray.min()} - {gray.max()}")
            
            _, black_mask = cv2.threshold(gray, self.black_threshold, 255, cv2.THRESH_BINARY_INV)
            black_pixel_count = np.sum(black_mask > 0)
            print(f"[调试] 黑色阈值: {self.black_threshold}")
            print(f"[调试] 二值化后黑色像素数量: {black_pixel_count}")
            
            # 形态学操作，去除噪声
            kernel = np.ones((3, 3), np.uint8)
            black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel)
            black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel)
            
            black_pixel_count_after = np.sum(black_mask > 0)
            print(f"[调试] 形态学处理后黑色像素数量: {black_pixel_count_after}")
            
            # ============================================================
            # 步骤2: 提取轮廓
            # ============================================================
            contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            print(f"[调试] 检测到的轮廓数量: {len(contours)}")
            
            if len(contours) == 0:
                print("错误：未检测到任何轮廓")
                return None, None, None
            
            # 找到最大的黑色区域
            largest_contour = max(contours, key=cv2.contourArea)
            largest_area = cv2.contourArea(largest_contour)
            
            print(f"[调试] 最大轮廓面积: {largest_area}")
            print(f"[调试] 最小面积阈值: {self.min_area}")
            
            if largest_area < self.min_area:
                print(f"错误：最大轮廓面积({largest_area})小于最小阈值({self.min_area})")
                return None, None, None
            
            # 转换轮廓为标准格式（降采样减少点数）
            epsilon = 0.5  # 降采样参数
            approx_contour = cv2.approxPolyDP(largest_contour, epsilon, False)
            contour_points = approx_contour.reshape(-1, 2)
            
            # ============================================================
            # 步骤3: 获取边界框和判断方向
            # ============================================================
            # 获取黑色区域的边界框
            x, y, w, h = cv2.boundingRect(largest_contour)
            print(f"[调试] 边界框: x={x}, y={y}, w={w}, h={h}")
            
            # 判断河流方向（水平 vs 垂直）
            is_horizontal = w > h
            print(f"[调试] 河流方向: {'水平' if is_horizontal else '垂直'}")
            
            # ============================================================
            # 步骤4: 提取中心线（直接采样法，确保连续性）
            # ============================================================
            center_line = []
            
            if is_horizontal:
                # 水平河流：逐列采样中心点
                sample_step = max(1, w // 500)  # 每500列采样一次（更密集）
                for col in range(x, x + w, sample_step):
                    column_mask = black_mask[:, col]
                    black_pixels = np.where(column_mask > 0)[0]
                    
                    if len(black_pixels) > 0:
                        # 中心点 = (最小y + 最大y) / 2
                        center_y = (black_pixels[0] + black_pixels[-1]) // 2
                        center_line.append([col, center_y])
            else:
                # 垂直河流：逐行采样中心点
                sample_step = max(1, h // 500)
                for row in range(y, y + h, sample_step):
                    row_mask = black_mask[row, :]
                    black_pixels = np.where(row_mask > 0)[0]
                    
                    if len(black_pixels) > 0:
                        # 中心点 = (最小x + 最大x) / 2
                        center_x = (black_pixels[0] + black_pixels[-1]) // 2
                        center_line.append([center_x, row])
            
            center_line = np.array(center_line, dtype=np.int32) if len(center_line) > 0 else None
            
            if center_line is None or len(center_line) == 0:
                print("错误：未能提取到中心线")
                return None, None, None
            
            print(f"[调试] 中心线点数: {len(center_line)}")
            
            # ============================================================
            # 步骤5: 直接采样边界（确保连续性）
            # ============================================================
            upper_boundary = []
            lower_boundary = []
            
            if is_horizontal:
                # 水平河流：逐列采样上下边界（与中心线采样一致）
                sample_step = max(1, w // 500)  # 与中心线采样密度一致
                for col in range(x, x + w, sample_step):
                    column_mask = black_mask[:, col]
                    black_pixels = np.where(column_mask > 0)[0]
                    
                    if len(black_pixels) > 0:
                        # 上边界 = 最小y
                        upper_boundary.append([col, black_pixels[0]])
                        # 下边界 = 最大y
                        lower_boundary.append([col, black_pixels[-1]])
            else:
                # 垂直河流：逐行采样左右边界（与中心线采样一致）
                sample_step = max(1, h // 500)  # 与中心线采样密度一致
                for row in range(y, y + h, sample_step):
                    row_mask = black_mask[row, :]
                    black_pixels = np.where(row_mask > 0)[0]
                    
                    if len(black_pixels) > 0:
                        # 上边界（左侧） = 最小x
                        upper_boundary.append([black_pixels[0], row])
                        # 下边界（右侧） = 最大x
                        lower_boundary.append([black_pixels[-1], row])
            
            # 转换为numpy数组
            upper_boundary = np.array(upper_boundary, dtype=np.int32) if len(upper_boundary) > 0 else None
            lower_boundary = np.array(lower_boundary, dtype=np.int32) if len(lower_boundary) > 0 else None
            
            print(f"[调试] 上边界点数: {len(upper_boundary) if upper_boundary is not None else 0}")
            print(f"[调试] 下边界点数: {len(lower_boundary) if lower_boundary is not None else 0}")
            print("=" * 60)
            
            return upper_boundary, center_line, lower_boundary
            
        except Exception as e:
            print(f"提取河流边界时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None, None
    
    def _fast_sort_points(self, points):
        """
        快速排序点（贪心最近邻，优化版）
        ===================================
        使用最近邻算法对点进行排序，限制最大迭代次数以提高速度。
        
        Args:
            points: 未排序的点数组 [(x1, y1), (x2, y2), ...]
        
        Returns:
            np.ndarray: 排序后的点数组
        """
        if len(points) <= 1:
            return points
        
        # 找到起点：选择最左上角的点
        start_idx = np.argmin(points[:, 0] + points[:, 1] * 0.1)
        
        sorted_points = [points[start_idx]]
        remaining_mask = np.ones(len(points), dtype=bool)
        remaining_mask[start_idx] = False
        
        # 贪心最近邻排序（限制最大点数）
        max_points = min(len(points), 200)  # 最多200个点
        
        while np.any(remaining_mask) and len(sorted_points) < max_points:
            current_point = sorted_points[-1]
            remaining_points = points[remaining_mask]
            
            # 找到最近的点（向量化计算）
            distances = np.sum((remaining_points - current_point) ** 2, axis=1)
            nearest_local_idx = np.argmin(distances)
            
            # 转换为原始索引
            remaining_indices = np.where(remaining_mask)[0]
            nearest_idx = remaining_indices[nearest_local_idx]
            
            # 添加最近的点
            sorted_points.append(points[nearest_idx])
            remaining_mask[nearest_idx] = False
        
        return np.array(sorted_points, dtype=np.int32)
    
    def _compute_tangents(self, points):
        """
        计算点序列的切线方向（向量化）
        ================================
        
        Args:
            points: 点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
        
        Returns:
            np.ndarray: 归一化切线数组，shape=(N, 2)
        """
        n = len(points)
        tangents = np.zeros((n, 2), dtype=np.float32)
        
        if n == 1:
            # 只有一个点，返回水平方向
            tangents[0] = [1.0, 0.0]
            return tangents
        
        # 首点：使用前向差分
        tangents[0] = points[1] - points[0]
        
        # 中间点：使用中心差分（向量化）
        if n > 2:
            tangents[1:-1] = points[2:] - points[:-2]
        
        # 末点：使用后向差分
        tangents[-1] = points[-1] - points[-2]
        
        # 归一化（向量化）
        lengths = np.linalg.norm(tangents, axis=1, keepdims=True)
        lengths[lengths == 0] = 1.0  # 避免除以零
        tangents = tangents / lengths
        
        return tangents
    
    def smooth_centerline_bezier(self, center_line, bezier_degree=3, num_points=100, segment_size=15):
        """
        使用分段贝塞尔曲线平滑中心线
        ==========================
        通过分段贝塞尔曲线拟合中心线，生成平滑的曲线，同时保留原始形状特征。
        
        Args:
            center_line: 输入中心线点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            bezier_degree (int): 贝塞尔曲线次数，默认3（三次贝塞尔）
                - 1: 线性（无平滑）
                - 2: 二次贝塞尔（轻度平滑）
                - 3: 三次贝塞尔（中度平滑，推荐）
                - 4-6: 高次贝塞尔（强烈平滑）
            num_points (int): 每段输出曲线的采样点数，默认100
            segment_size (int): 每段使用的原始点数，默认15
                - 值越小，越接近原始形状
                - 值越大，平滑效果越强
        
        Returns:
            np.ndarray: 平滑后的中心线点数组
        """
        if center_line is None or len(center_line) < 2:
            return center_line
        
        try:
            n = len(center_line)
            
            # 如果点数太少，使用单段贝塞尔曲线
            if n <= segment_size:
                # 使用所有点作为控制点（但限制最大控制点数）
                max_control_points = min(n, 12)  # 限制最多12个控制点避免过拟合
                if n > max_control_points:
                    control_indices = np.linspace(0, n - 1, max_control_points, dtype=int)
                    control_points = center_line[control_indices]
                else:
                    control_points = center_line
                
                # 计算单段贝塞尔曲线
                t_values = np.linspace(0, 1, num_points)
                smoothed_line = []
                degree = len(control_points) - 1
                
                for t in t_values:
                    temp_points = control_points.copy().astype(np.float64)
                    for r in range(1, degree + 1):
                        for i in range(degree + 1 - r):
                            temp_points[i] = (1 - t) * temp_points[i] + t * temp_points[i + 1]
                    smoothed_line.append(temp_points[0])
                
                return np.array(smoothed_line, dtype=np.int32)
            
            # 分段处理
            smoothed_segments = []
            step_size = max(segment_size // 2, 1)  # 重叠处理避免不连续
            
            for i in range(0, n, step_size):
                end_idx = min(i + segment_size, n)
                segment = center_line[i:end_idx]
                
                if len(segment) < bezier_degree + 1:
                    # 如果段太短，直接添加
                    if i == 0 or len(smoothed_segments) == 0:
                        smoothed_segments.append(segment)
                    continue
                
                # 为每段选择控制点
                seg_len = len(segment)
                num_control_points = min(seg_len, bezier_degree + 3)  # 每段使用更多控制点
                
                if seg_len <= num_control_points:
                    control_points = segment
                else:
                    control_indices = np.linspace(0, seg_len - 1, num_control_points, dtype=int)
                    control_points = segment[control_indices]
                
                # 计算该段的贝塞尔曲线
                points_per_segment = max(num_points // (n // step_size + 1), 10)
                t_values = np.linspace(0, 1, points_per_segment)
                segment_smoothed = []
                degree = len(control_points) - 1
                
                for t in t_values:
                    temp_points = control_points.copy().astype(np.float64)
                    for r in range(1, degree + 1):
                        for i_inner in range(degree + 1 - r):
                            temp_points[i_inner] = (1 - t) * temp_points[i_inner] + t * temp_points[i_inner + 1]
                    segment_smoothed.append(temp_points[0])
                
                smoothed_segments.append(np.array(segment_smoothed))
            
            # 合并所有段
            if len(smoothed_segments) == 0:
                return center_line
            
            result = smoothed_segments[0]
            for seg in smoothed_segments[1:]:
                # 避免重复点
                if len(result) > 0 and len(seg) > 0:
                    if np.array_equal(result[-1], seg[0]):
                        result = np.vstack([result, seg[1:]])
                    else:
                        result = np.vstack([result, seg])
                else:
                    result = np.vstack([result, seg])
            
            return np.array(result, dtype=np.int32)
            
        except Exception as e:
            print(f"贝塞尔曲线平滑失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return center_line
    
    def smooth_centerline_cubic_spline(self, center_line, smoothing_factor=0, num_points=100):
        """
        使用三次样条插值平滑中心线
        ============================
        通过三次样条插值生成平滑曲线，保证曲线通过所有原始点。
        
        Args:
            center_line: 输入中心线点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            smoothing_factor (float): 平滑因子，默认0
                - 0: 曲线精确通过所有点（插值）
                - > 0: 允许曲线偏离点，值越大越平滑（拟合）
                - 建议范围：0-100
            num_points (int): 输出曲线的采样点数，默认100
        
        Returns:
            np.ndarray: 平滑后的中心线点数组，shape=(num_points, 2)
        """
        if center_line is None or len(center_line) < 2:
            return center_line
        
        try:
            from scipy.interpolate import UnivariateSpline
            
            n = len(center_line)
            
            # 如果点数太少，直接返回
            if n < 4:
                return center_line
            
            # 创建参数化变量（累积弧长）
            distances = np.sqrt(np.sum(np.diff(center_line, axis=0) ** 2, axis=1))
            t = np.zeros(n)
            t[1:] = np.cumsum(distances)
            
            # 归一化到 [0, 1]
            if t[-1] > 0:
                t = t / t[-1]
            
            # 对x和y分别进行三次样条插值
            spline_x = UnivariateSpline(t, center_line[:, 0], s=smoothing_factor, k=3)
            spline_y = UnivariateSpline(t, center_line[:, 1], s=smoothing_factor, k=3)
            
            # 生成新的采样点
            t_new = np.linspace(0, 1, num_points)
            x_new = spline_x(t_new)
            y_new = spline_y(t_new)
            
            smoothed_line = np.column_stack([x_new, y_new])
            
            return smoothed_line.astype(np.int32)
            
        except ImportError:
            print("警告：未安装scipy，使用线性插值代替三次样条")
            # 降级到线性插值
            return self._linear_interpolate(center_line, num_points)
        except Exception as e:
            print(f"三次样条平滑失败: {str(e)}")
            return center_line
    
    def smooth_centerline_moving_average(self, center_line, window_size=5, fix_endpoints=True):
        """
        使用移动平均平滑中心线
        ======================
        通过滑动窗口的平均值平滑曲线，简单高效。
        
        Args:
            center_line: 输入中心线点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            window_size (int): 滑动窗口大小，默认5
                - 必须是奇数，如果是偶数会自动+1
                - 值越大，平滑效果越强
                - 建议范围：3-15
                - 3: 轻度平滑
                - 5-7: 中度平滑（推荐）
                - 9-15: 强烈平滑
            fix_endpoints (bool): 是否固定端点，默认True
                - True: 保持起点和终点位置不变，从端点到中间平滑过渡
                - False: 对所有点（包括端点）进行平滑处理
        
        Returns:
            np.ndarray: 平滑后的中心线点数组，shape与输入相同
        """
        if center_line is None or len(center_line) < 3:
            return center_line
        
        try:
            # 确保window_size是奇数
            if window_size % 2 == 0:
                window_size += 1
            
            # 如果窗口大于点数，调整窗口大小
            if window_size > len(center_line):
                window_size = len(center_line) if len(center_line) % 2 == 1 else len(center_line) - 1
            
            half_window = window_size // 2
            n = len(center_line)
            smoothed_line = np.zeros_like(center_line, dtype=np.float64)
            
            # 第一步：对所有点进行移动平均计算
            for i in range(n):
                # 确定窗口范围
                start = max(0, i - half_window)
                end = min(n, i + half_window + 1)
                
                # 计算窗口内的平均值
                smoothed_line[i] = np.mean(center_line[start:end], axis=0)
            
            # 第二步：如果启用端点固定，进行特殊处理
            if fix_endpoints and n > 2:
                # 1. 固定起点和终点
                smoothed_line[0] = center_line[0].astype(np.float64)
                smoothed_line[-1] = center_line[-1].astype(np.float64)
                
                # 2. 在端点附近创建平滑过渡区域
                # 过渡区域长度 = half_window
                transition_length = half_window
                
                # 起点过渡区域：从起点到第 transition_length 个点
                for i in range(1, min(transition_length + 1, n - 1)):
                    # 计算过渡权重：距离起点越近，原始点权重越大
                    # weight: 从 1.0 (完全保留原始) 渐变到 0.0 (完全使用平滑值)
                    weight = 1.0 - (i / transition_length)
                    # 线性插值：混合原始点和平滑点
                    smoothed_line[i] = (weight * center_line[i] + 
                                       (1 - weight) * smoothed_line[i])
                
                # 终点过渡区域：从倒数第 transition_length 个点到终点
                for i in range(max(n - transition_length - 1, 1), n - 1):
                    # 计算过渡权重：距离终点越近，原始点权重越大
                    distance_from_end = n - 1 - i
                    weight = 1.0 - (distance_from_end / transition_length)
                    # 线性插值：混合原始点和平滑点
                    smoothed_line[i] = (weight * center_line[i] + 
                                       (1 - weight) * smoothed_line[i])
            
            return smoothed_line.astype(np.int32)
            
        except Exception as e:
            print(f"移动平均平滑失败: {str(e)}")
            return center_line
    
    def smooth_centerline_gaussian(self, center_line, sigma=2.0, fix_endpoints=True):
        """
        使用高斯滤波平滑中心线
        ======================
        通过高斯核加权平均平滑曲线，边缘保持较好。
        
        Args:
            center_line: 输入中心线点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            sigma (float): 高斯核标准差，默认2.0
                - 值越大，平滑效果越强
                - 建议范围：0.5-5.0
                - 0.5-1.0: 轻度平滑
                - 1.5-2.5: 中度平滑（推荐）
                - 3.0-5.0: 强烈平滑
            fix_endpoints (bool): 是否固定端点，默认True
                - True: 保持起点和终点位置不变，从端点到中间平滑过渡
                - False: 对所有点（包括端点）进行平滑处理
        
        Returns:
            np.ndarray: 平滑后的中心线点数组，shape与输入相同
        """
        if center_line is None or len(center_line) < 3:
            return center_line
        
        try:
            # 计算高斯核大小（通常取6*sigma）
            kernel_size = int(6 * sigma)
            if kernel_size % 2 == 0:
                kernel_size += 1
            
            # 如果核大于点数，调整核大小
            if kernel_size > len(center_line):
                kernel_size = len(center_line) if len(center_line) % 2 == 1 else len(center_line) - 1
                sigma = kernel_size / 6.0
            
            half_kernel = kernel_size // 2
            n = len(center_line)
            
            # 生成高斯核
            x = np.arange(-half_kernel, half_kernel + 1)
            gaussian_kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
            gaussian_kernel = gaussian_kernel / np.sum(gaussian_kernel)  # 归一化
            
            smoothed_line = np.zeros_like(center_line, dtype=np.float64)
            
            # 第一步：对所有点进行高斯滤波计算
            for i in range(n):
                # 确定窗口范围
                start = max(0, i - half_kernel)
                end = min(n, i + half_kernel + 1)
                
                # 计算对应的核范围
                kernel_start = half_kernel - (i - start)
                kernel_end = half_kernel + (end - i)
                
                # 提取窗口内的点和对应的核权重
                window_points = center_line[start:end]
                window_kernel = gaussian_kernel[kernel_start:kernel_end]
                
                # 归一化权重（处理边界情况）
                window_kernel = window_kernel / np.sum(window_kernel)
                
                # 加权平均
                smoothed_line[i] = np.sum(window_points * window_kernel[:, np.newaxis], axis=0)
            
            # 第二步：如果启用端点固定，进行特殊处理
            if fix_endpoints and n > 2:
                # 1. 固定起点和终点
                smoothed_line[0] = center_line[0].astype(np.float64)
                smoothed_line[-1] = center_line[-1].astype(np.float64)
                
                # 2. 在端点附近创建平滑过渡区域
                # 过渡区域长度 = half_kernel
                transition_length = half_kernel
                
                # 起点过渡区域：从起点到第 transition_length 个点
                for i in range(1, min(transition_length + 1, n - 1)):
                    # 计算过渡权重：距离起点越近，原始点权重越大
                    # weight: 从 1.0 (完全保留原始) 渐变到 0.0 (完全使用平滑值)
                    weight = 1.0 - (i / transition_length)
                    # 线性插值：混合原始点和平滑点
                    smoothed_line[i] = (weight * center_line[i] + 
                                       (1 - weight) * smoothed_line[i])
                
                # 终点过渡区域：从倒数第 transition_length 个点到终点
                for i in range(max(n - transition_length - 1, 1), n - 1):
                    # 计算过渡权重：距离终点越近，原始点权重越大
                    distance_from_end = n - 1 - i
                    weight = 1.0 - (distance_from_end / transition_length)
                    # 线性插值：混合原始点和平滑点
                    smoothed_line[i] = (weight * center_line[i] + 
                                       (1 - weight) * smoothed_line[i])
            
            return smoothed_line.astype(np.int32)
            
        except Exception as e:
            print(f"高斯滤波平滑失败: {str(e)}")
            return center_line
    
    def _linear_interpolate(self, points, num_points):
        """
        线性插值辅助函数
        ================
        当scipy不可用时的降级方案。
        
        Args:
            points: 输入点数组
            num_points: 输出点数
        
        Returns:
            np.ndarray: 插值后的点数组
        """
        n = len(points)
        distances = np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1))
        t = np.zeros(n)
        t[1:] = np.cumsum(distances)
        
        if t[-1] > 0:
            t = t / t[-1]
        
        t_new = np.linspace(0, 1, num_points)
        x_new = np.interp(t_new, t, points[:, 0])
        y_new = np.interp(t_new, t, points[:, 1])
        
        return np.column_stack([x_new, y_new]).astype(np.int32)
    
    def perturb_centerline_with_normal(self, 
                                       center_line,              # 输入的中心线点数组
                                       num_mid_points=3,         # 内部控制点数量
                                       min_segment_length=50,    # 最小线段长度
                                       max_segment_length=200,   # 最大线段长度
                                       segment_uniformity=0.5,   # 线段均匀度[0,1]
                                       offset_min=-30,           # 法线偏移最小值
                                       offset_max=30):           # 法线偏移最大值
        """
        对中心线进行扰动处理（重构版）
        ================================
        从中心线中选择N个内部点+两个端点，将内部点沿法线方向随机移动，
        然后通过插值连接这些点返回新的中心线。
        
        Args:
            center_line: 中心线点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            
            # 接口1：选取的内部点数量
            num_mid_points (int): 中部选取的点数量，默认3
                - 建议范围：1-10
                - 值越大，曲线越复杂
            
            # 接口2&3：线段长度控制
            min_segment_length (int): 最小线段长度（像素），默认50
            max_segment_length (int): 最大线段长度（像素），默认200
                - 差值 = max - min，控制线段长度变化范围
                - 值越大，河流越不均匀
            
            segment_uniformity (float): 线段长度均匀度，范围[0, 1]，默认0.5
                - 0: 完全随机分布（变化大）
                - 1: 均匀分布（接近等距）
                - 中间值: 部分随机 + 部分均匀
            
            # 接口4：法线偏移范围
            offset_min (float): 沿法线方向的最小偏移（像素），默认-30
            offset_max (float): 沿法线方向的最大偏移（像素），默认30
                - 负值向一侧，正值向另一侧
                - 范围越大，曲线越弯曲
        
        Returns:
            np.ndarray: 扰动后的中心线点数组，如果失败返回原中心线
            )
        """
        # ============================================================
        # 参数验证和边界检查
        # ============================================================
        if center_line is None or len(center_line) < 2:
            return center_line  # 中心线为空或点数不足，直接返回
        
        num_mid_points = max(0, int(num_mid_points))  # 确保内部点数量为非负整数
        
        # 如果不需要内部点，直接返回端点连线
        if num_mid_points == 0:
            return np.array([center_line[0], center_line[-1]])
        
        # 检查中心线是否足够长以容纳指定数量的内部点
        if len(center_line) < num_mid_points + 2:
            return center_line  # 点数不足，返回原中心线
        
        try:
            # ============================================================
            # 步骤1: 获取中心线的端点（固定不变）
            # ============================================================
            start_point = center_line[0].astype(np.float32)   # 起点
            end_point = center_line[-1].astype(np.float32)    # 终点
            
            # ============================================================
            # 步骤2: 确定内部点的选择范围
            # ============================================================
            n_points = len(center_line)                       # 中心线总点数
            mid_start = int(n_points * 0.05)                  # 排除首尾5%的点
            mid_end = int(n_points * 0.95)                    # 避免选到过于靠近端点的位置
            
            # 如果中部区域点数不足，扩大选择范围
            if mid_end - mid_start < num_mid_points:
                mid_start = 1                                  # 至少从第2个点开始
                mid_end = n_points - 1                         # 至少到倒数第2个点结束
            
            # 再次检查：如果仍然不足，返回原中心线
            if mid_end - mid_start < num_mid_points:
                return center_line
            
            # ============================================================
            # 步骤3: 根据segment_uniformity参数选择内部点的位置
            # ============================================================
            # 三种策略：均匀分布、随机分布、混合分布
            
            if segment_uniformity >= 0.9:
                # -------------------- 策略1: 高均匀度 --------------------
                # 等距选择点，确保内部点均匀分布
                step = (mid_end - mid_start) / (num_mid_points + 1)
                mid_indices = [int(mid_start + step * (i + 1)) for i in range(num_mid_points)]
                
            elif segment_uniformity <= 0.1:
                # -------------------- 策略2: 低均匀度 --------------------
                # 完全随机选择，点的位置不可预测
                mid_indices = sorted(random.sample(range(mid_start, mid_end), num_mid_points))
                
            else:
                # -------------------- 策略3: 混合策略 --------------------
                # 在等距基础上添加随机扰动，平衡均匀性和随机性
                
                # 3.1 先计算等距的基准点位置
                step = (mid_end - mid_start) / (num_mid_points + 1)
                base_indices = [mid_start + step * (i + 1) for i in range(num_mid_points)]
                
                # 3.2 计算随机扰动范围（uniformity越小，扰动越大）
                random_range = int(step * (1 - segment_uniformity))
                
                # 3.3 对每个基准点添加随机偏移
                mid_indices = []
                for base_idx in base_indices:
                    offset = random.randint(-random_range, random_range)
                    perturbed_idx = int(base_idx + offset)
                    # 确保索引在有效范围内
                    perturbed_idx = max(mid_start, min(mid_end - 1, perturbed_idx))
                    mid_indices.append(perturbed_idx)
                
                # 3.4 去重并排序（可能有重复的索引）
                mid_indices = sorted(list(set(mid_indices)))
                
                # 3.5 如果去重后点数不足，补充随机点
                while len(mid_indices) < num_mid_points:
                    new_idx = random.randint(mid_start, mid_end - 1)
                    if new_idx not in mid_indices:
                        mid_indices.append(new_idx)
                        mid_indices = sorted(mid_indices)
            
            # ============================================================
            # 步骤4: 计算每个内部点的法线方向，并沿法线移动
            # ============================================================
            perturbed_mid_points = []  # 存储扰动后的内部点
            
            for idx in mid_indices:
                # 4.1 获取当前点的坐标
                point = center_line[idx].astype(np.float32)
                
                # 4.2 计算该点处的切线方向（使用前后点的差分）
                if idx > 0 and idx < n_points - 1:
                    # 常规情况：使用前后点计算切线
                    tangent = center_line[idx + 1].astype(np.float32) - center_line[idx - 1].astype(np.float32)
                elif idx == 0:
                    # 边界情况：第一个点，只能用后一个点
                    tangent = center_line[idx + 1].astype(np.float32) - center_line[idx].astype(np.float32)
                else:
                    # 边界情况：最后一个点，只能用前一个点
                    tangent = center_line[idx].astype(np.float32) - center_line[idx - 1].astype(np.float32)
                
                # 4.3 归一化切线向量（单位向量）
                tangent_length = np.linalg.norm(tangent)
                if tangent_length > 0:
                    tangent = tangent / tangent_length  # 单位化
                else:
                    # 退化情况：切线长度为0，使用默认水平方向
                    tangent = np.array([1.0, 0.0], dtype=np.float32)
                
                # 4.4 计算法线方向（切线逆时针旋转90度）
                # 法线 = [-tangent_y, tangent_x]
                normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
                
                # 4.5 随机生成偏移距离（在用户指定的范围内）
                offset_distance = random.uniform(offset_min, offset_max)
                
                # 4.6 沿法线方向移动点
                # 新位置 = 原位置 + 法线方向 × 偏移距离
                perturbed_point = point + normal * offset_distance
                perturbed_mid_points.append(perturbed_point)
            
            # ============================================================
            # 步骤5: 收集所有关键点并按x坐标排序
            # ============================================================
            # 5.1 合并端点和扰动后的内部点
            key_points = [start_point] + perturbed_mid_points + [end_point]
            key_points = np.array(key_points, dtype=np.float32)
            
            # 5.2 按x坐标排序（确保从左到右连接）
            sorted_indices = np.argsort(key_points[:, 0])
            key_points = key_points[sorted_indices]
            
            # ============================================================
            # 步骤6: 在关键点之间进行插值，生成完整的新中心线
            # ============================================================
            new_center_line = []  # 存储插值后的所有点
            
            # 6.1 遍历每对相邻的关键点
            for i in range(len(key_points) - 1):
                p1 = key_points[i]      # 当前点
                p2 = key_points[i + 1]  # 下一个点
                
                # 6.2 计算两点之间的欧氏距离
                distance = np.linalg.norm(p2 - p1)
                
                # 6.3 根据min/max_segment_length和uniformity决定插值点数
                # 三种策略对应不同的均匀度
                
                if segment_uniformity >= 0.9:
                    # -------- 策略1: 高均匀度 --------
                    # 使用平均线段长度，所有线段接近相同长度
                    avg_segment_length = (min_segment_length + max_segment_length) / 2
                    num_points = max(2, int(distance / avg_segment_length))
                    
                elif segment_uniformity <= 0.1:
                    # -------- 策略2: 低均匀度 --------
                    # 每段使用完全随机的线段长度
                    random_segment_length = random.uniform(min_segment_length, max_segment_length)
                    num_points = max(2, int(distance / random_segment_length))
                    
                else:
                    # -------- 策略3: 混合策略 --------
                    # 在平均值附近添加随机波动
                    avg_segment_length = (min_segment_length + max_segment_length) / 2
                    # 波动范围随uniformity减小而增大
                    random_range = (max_segment_length - min_segment_length) * (1 - segment_uniformity)
                    segment_length = avg_segment_length + random.uniform(-random_range/2, random_range/2)
                    num_points = max(2, int(distance / segment_length))
                
                # 6.4 在两点之间进行线性插值
                for t in np.linspace(0, 1, num_points, endpoint=False):
                    # 线性插值公式: P = P1*(1-t) + P2*t
                    interpolated_point = p1 * (1 - t) + p2 * t
                    new_center_line.append(interpolated_point)
            
            # 6.5 添加最后一个关键点
            new_center_line.append(key_points[-1])
            
            # 6.6 转换为整数数组（像素坐标必须是整数）
            new_center_line = np.array(new_center_line, dtype=np.int32)
            
            return new_center_line
            
        except Exception as e:
            # ============================================================
            # 异常处理：如果处理过程中出现任何错误，返回原中心线
            # ============================================================
            print(f"扰动中心线时出错: {str(e)}")
            return center_line  # 确保函数总能返回有效结果
    
    def regenerate_boundaries_from_perturbed_center(self, 
                                                     upper_boundary, 
                                                     center_line, 
                                                     lower_boundary,
                                                     perturbed_center_line,
                                                     distance_weight=1.0):
        """
        根据扰动后的中心线重新生成上下边界
        ====================================
        根据原始边界与原始中心线的距离关系，以及扰动后的新中心线，
        重新生成保持相对距离关系的新上下边界。
        
        Args:
            upper_boundary: 原始上边界点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            center_line: 原始中心线点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            lower_boundary: 原始下边界点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            perturbed_center_line: 扰动后的中心线点数组 [(x1, y1), (x2, y2), ...], shape=(M, 2)
            distance_weight: 距离的加权系数，默认1.0
                - 1.0: 保持原始距离
                - >1.0: 增大河流宽度
                - <1.0: 减小河流宽度
                - 建议范围：0.5 - 2.0
        
        Returns:
            tuple: (new_upper_boundary, new_lower_boundary)
                - new_upper_boundary: 新的上边界点数组
                - new_lower_boundary: 新的下边界点数组
                如果处理失败，返回 (None, None)
        
        算法原理：
            1. 计算原始边界与原始中心线的垂直距离
            2. 对于扰动后中心线的每个点，计算其法线方向
            3. 沿法线方向按加权距离生成新的边界点
        
        使用示例：
            # 基本用法
            new_upper, new_lower = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper, center, lower, perturbed_center
            )
            
            # 增大河流宽度（1.5倍）
            new_upper, new_lower = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper, center, lower, perturbed_center, distance_weight=1.5
            )
            
            # 减小河流宽度（0.7倍）
            new_upper, new_lower = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper, center, lower, perturbed_center, distance_weight=0.7
            )
        """
        # ============================================================
        # 参数验证
        # ============================================================
        if (upper_boundary is None or center_line is None or 
            lower_boundary is None or perturbed_center_line is None):
            return None, None
        
        if (len(upper_boundary) == 0 or len(center_line) == 0 or 
            len(lower_boundary) == 0 or len(perturbed_center_line) == 0):
            return None, None
        
        try:
            # ============================================================
            # 步骤1: 计算原始边界与原始中心线的距离
            # ============================================================
            # 确保所有数组长度一致（使用原始中心线长度作为基准）
            n_points = len(center_line)
            
            # 如果长度不一致，进行插值或采样
            if len(upper_boundary) != n_points:
                # 简单采样：按比例选取点
                indices = np.linspace(0, len(upper_boundary) - 1, n_points, dtype=int)
                upper_boundary = upper_boundary[indices]
            
            if len(lower_boundary) != n_points:
                indices = np.linspace(0, len(lower_boundary) - 1, n_points, dtype=int)
                lower_boundary = lower_boundary[indices]
            
            # 计算上边界到中心线的垂直距离（带符号）
            upper_distances = []
            lower_distances = []
            
            for i in range(n_points):
                # 计算该点处中心线的法线方向
                if i > 0 and i < n_points - 1:
                    # 使用前后点计算切线
                    tangent = center_line[i + 1].astype(np.float32) - center_line[i - 1].astype(np.float32)
                elif i == 0:
                    tangent = center_line[i + 1].astype(np.float32) - center_line[i].astype(np.float32)
                else:
                    tangent = center_line[i].astype(np.float32) - center_line[i - 1].astype(np.float32)
                
                # 归一化切线
                tangent_length = np.linalg.norm(tangent)
                if tangent_length > 0:
                    tangent = tangent / tangent_length
                else:
                    tangent = np.array([1.0, 0.0], dtype=np.float32)
                
                # 计算法线（垂直于切线）
                normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
                
                # 计算上边界点到中心线点的向量
                upper_vec = upper_boundary[i].astype(np.float32) - center_line[i].astype(np.float32)
                # 计算在法线方向上的投影（带符号的距离）
                upper_dist = np.dot(upper_vec, normal)
                upper_distances.append(upper_dist)
                
                # 计算下边界点到中心线点的向量
                lower_vec = lower_boundary[i].astype(np.float32) - center_line[i].astype(np.float32)
                # 计算在法线方向上的投影
                lower_dist = np.dot(lower_vec, normal)
                lower_distances.append(lower_dist)
            
            # ============================================================
            # 步骤2: 对距离进行插值，匹配扰动后中心线的点数
            # ============================================================
            m_points = len(perturbed_center_line)
            
            if m_points != n_points:
                # 使用线性插值调整距离数组的长度
                x_old = np.linspace(0, 1, n_points)
                x_new = np.linspace(0, 1, m_points)
                
                upper_distances_interp = np.interp(x_new, x_old, upper_distances)
                lower_distances_interp = np.interp(x_new, x_old, lower_distances)
            else:
                upper_distances_interp = np.array(upper_distances)
                lower_distances_interp = np.array(lower_distances)
            
            # ============================================================
            # 步骤3: 根据扰动后的中心线和距离生成新边界
            # ============================================================
            new_upper_boundary = []
            new_lower_boundary = []
            
            for i in range(m_points):
                # 计算扰动后中心线该点处的法线方向
                if i > 0 and i < m_points - 1:
                    tangent = perturbed_center_line[i + 1].astype(np.float32) - perturbed_center_line[i - 1].astype(np.float32)
                elif i == 0:
                    tangent = perturbed_center_line[i + 1].astype(np.float32) - perturbed_center_line[i].astype(np.float32)
                else:
                    tangent = perturbed_center_line[i].astype(np.float32) - perturbed_center_line[i - 1].astype(np.float32)
                
                # 归一化切线
                tangent_length = np.linalg.norm(tangent)
                if tangent_length > 0:
                    tangent = tangent / tangent_length
                else:
                    tangent = np.array([1.0, 0.0], dtype=np.float32)
                
                # 计算法线
                normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
                
                # 应用距离加权
                weighted_upper_dist = upper_distances_interp[i] * distance_weight
                weighted_lower_dist = lower_distances_interp[i] * distance_weight
                
                # 生成新的边界点
                center_point = perturbed_center_line[i].astype(np.float32)
                new_upper_point = center_point + normal * weighted_upper_dist
                new_lower_point = center_point + normal * weighted_lower_dist
                
                new_upper_boundary.append(new_upper_point)
                new_lower_boundary.append(new_lower_point)
            
            # ============================================================
            # 步骤4: 转换为整数数组并返回
            # ============================================================
            new_upper_boundary = np.array(new_upper_boundary, dtype=np.int32)
            new_lower_boundary = np.array(new_lower_boundary, dtype=np.int32)
            
            return new_upper_boundary, new_lower_boundary
            
        except Exception as e:
            print(f"重新生成边界时出错: {str(e)}")
            return None, None
    
    def generate_river_region_from_boundaries(self, 
                                               upper_boundary, 
                                               lower_boundary,
                                               image_width=None,
                                               image_height=None,
                                               fill_color=(0, 0, 0)):
        """
        根据上下边界生成河流区域
        ==========================
        根据上下边界点数组，生成填充的河流区域图像。
        
        Args:
            upper_boundary: 上边界点数组 [(x1, y1), (x2, y2), ...], shape=(N, 2)
            lower_boundary: 下边界点数组 [(x1, y1), (x2, y2), ...], shape=(M, 2)
            image_width: 输出图像宽度（像素），如果为None则自动计算
            image_height: 输出图像高度（像素），如果为None则自动计算
            fill_color: 填充颜色（BGR格式），默认黑色(0, 0, 0)
        
        Returns:
            np.ndarray: 包含河流区域的图像（OpenCV格式，BGR），如果失败返回None
        
        算法原理：
            1. 确定图像尺寸（基于边界点的范围）
            2. 创建白色背景图像
            3. 构建河流多边形（上边界 + 反向的下边界）
            4. 使用cv2.fillPoly填充多边形区域
        
        使用示例：
            # 基本用法（自动计算图像尺寸）
            river_image = picture_processor.generate_river_region_from_boundaries(
                upper_boundary, 
                lower_boundary
            )
            
            # 指定图像尺寸
            river_image = picture_processor.generate_river_region_from_boundaries(
                upper_boundary, 
                lower_boundary,
                image_width=800,
                image_height=600
            )
            
            # 使用自定义颜色（深蓝色）
            river_image = picture_processor.generate_river_region_from_boundaries(
                upper_boundary, 
                lower_boundary,
                fill_color=(139, 69, 19)  # 深蓝色
            )
        """
        # ============================================================
        # 参数验证
        # ============================================================
        if upper_boundary is None or lower_boundary is None:
            return None
        
        if len(upper_boundary) == 0 or len(lower_boundary) == 0:
            return None
        
        try:
            # ============================================================
            # 步骤1: 确定图像尺寸
            # ============================================================
            if image_width is None or image_height is None:
                # 自动计算：找到所有点的边界框
                all_points = np.vstack([upper_boundary, lower_boundary])
                
                min_x = int(np.min(all_points[:, 0]))
                max_x = int(np.max(all_points[:, 0]))
                min_y = int(np.min(all_points[:, 1]))
                max_y = int(np.max(all_points[:, 1]))
                
                # 添加边距（10%）
                margin_x = int((max_x - min_x) * 0.1)
                margin_y = int((max_y - min_y) * 0.1)
                
                if image_width is None:
                    image_width = max_x - min_x + 2 * margin_x
                if image_height is None:
                    image_height = max_y - min_y + 2 * margin_y
                
                # 调整点的坐标（平移到新坐标系）
                offset_x = margin_x - min_x
                offset_y = margin_y - min_y
                
                upper_boundary = upper_boundary + np.array([offset_x, offset_y])
                lower_boundary = lower_boundary + np.array([offset_x, offset_y])
            
            # 确保尺寸有效
            image_width = max(100, int(image_width))
            image_height = max(100, int(image_height))
            
            # ============================================================
            # 步骤2: 创建白色背景图像
            # ============================================================
            output_image = np.ones((image_height, image_width, 3), dtype=np.uint8) * 255
            
            # ============================================================
            # 步骤3: 构建河流多边形
            # ============================================================
            # 确保上下边界按x坐标排序
            upper_sorted_indices = np.argsort(upper_boundary[:, 0])
            upper_sorted = upper_boundary[upper_sorted_indices]
            
            lower_sorted_indices = np.argsort(lower_boundary[:, 0])
            lower_sorted = lower_boundary[lower_sorted_indices]
            
            # 构建多边形：上边界（从左到右）+ 下边界（从右到左）
            # 这样形成一个闭合的多边形
            polygon_points = np.vstack([
                upper_sorted,           # 上边界：从左到右
                lower_sorted[::-1]      # 下边界：从右到左（反向）
            ])
            
            # 转换为int32类型（cv2.fillPoly要求）
            polygon_points = polygon_points.astype(np.int32)
            
            # ============================================================
            # 步骤4: 填充多边形区域
            # ============================================================
            cv2.fillPoly(output_image, [polygon_points], fill_color)
            
            return output_image
            
        except Exception as e:
            print(f"生成河流区域时出错: {str(e)}")
            return None
    
    def create_grid_on_image(self, image, grid_width):
        """
        在图像上创建正方形网格
        ========================
        根据图像大小和网格宽度，将图像均匀地用正方形网格等分。
        
        Args:
            image: 输入图像（OpenCV格式，BGR）
            grid_width: 网格的宽度（像素），每个网格为正方形
        
        Returns:
            tuple: (grid_image, grid_info)
                - grid_image: 绘制了网格线的图像
                - grid_info: 网格信息字典
                    {
                        'rows': 行数,
                        'cols': 列数,
                        'grid_width': 网格宽度,
                        'cells': [((x1, y1), (x2, y2)), ...] 每个网格的坐标
                    }
                如果失败，返回 (None, None)
        
        使用示例：
            # 创建50像素的网格
            grid_image, grid_info = picture_processor.create_grid_on_image(
                image, 
                grid_width=50
            )
            
            print(f"网格行数: {grid_info['rows']}")
            print(f"网格列数: {grid_info['cols']}")
            print(f"总网格数: {len(grid_info['cells'])}")
        """
        # ============================================================
        # 参数验证
        # ============================================================
        if image is None:
            return None, None
        
        if grid_width <= 0:
            print("网格宽度必须大于0")
            return None, None
        
        try:
            # ============================================================
            # 步骤1: 获取图像尺寸
            # ============================================================
            image_height, image_width = image.shape[:2]
            
            # ============================================================
            # 步骤2: 计算网格的行列数
            # ============================================================
            # 向上取整，确保覆盖整个图像
            cols = int(np.ceil(image_width / grid_width))
            rows = int(np.ceil(image_height / grid_width))
            
            # ============================================================
            # 步骤3: 创建网格信息
            # ============================================================
            cells = []  # 存储每个网格的坐标
            
            for row in range(rows):
                for col in range(cols):
                    # 计算网格的左上角和右下角坐标
                    x1 = col * grid_width
                    y1 = row * grid_width
                    x2 = min(x1 + grid_width, image_width)   # 不超过图像宽度
                    y2 = min(y1 + grid_width, image_height)  # 不超过图像高度
                    
                    cells.append(((x1, y1), (x2, y2)))
            
            # 组织网格信息
            grid_info = {
                'rows': rows,
                'cols': cols,
                'grid_width': grid_width,
                'cells': cells,
                'image_width': image_width,
                'image_height': image_height
            }
            
            # ============================================================
            # 步骤4: 在图像上绘制网格线
            # ============================================================
            grid_image = image.copy()
            
            # 绘制垂直线
            for col in range(cols + 1):
                x = col * grid_width
                if x <= image_width:
                    cv2.line(grid_image, (x, 0), (x, image_height), (200, 200, 200), 1)
            
            # 绘制水平线
            for row in range(rows + 1):
                y = row * grid_width
                if y <= image_height:
                    cv2.line(grid_image, (0, y), (image_width, y), (200, 200, 200), 1)
            
            return grid_image, grid_info
            
        except Exception as e:
            print(f"创建网格时出错: {str(e)}")
            return None, None
    
    def find_intersecting_grids_and_create_region(self, black_region_image, grid_info):
        """
        找到与黑色区域相交的网格并生成新的黑色区域
        ================================================
        判断哪些网格与黑色区域有交集，将这些网格记录下来，
        并将有交集的网格变成新的黑色区域，返回新图像和整体轮廓。
        
        Args:
            black_region_image: 包含黑色区域的图像（OpenCV格式，BGR）
            grid_info: 网格信息字典（由create_grid_on_image生成）
        
        Returns:
            tuple: (result_image, contour, intersecting_cells)
                - result_image: 新的黑色区域图像（有交集的网格被填充为黑色）
                - contour: 整体轮廓（外轮廓点数组）
                - intersecting_cells: 有交集的网格列表 [cell_index1, cell_index2, ...]
                如果失败，返回 (None, None, None)
        
        算法原理：
            1. 将图像转换为灰度图并二值化
            2. 遍历每个网格，检查网格内是否有黑色像素
            3. 如果有黑色像素，将整个网格填充为黑色
            4. 提取整体轮廓
        
        使用示例：
            # 1. 创建网格
            grid_image, grid_info = picture_processor.create_grid_on_image(
                image, grid_width=50
            )
            
            # 2. 找到相交的网格并生成新区域
            result, contour, cells = picture_processor.find_intersecting_grids_and_create_region(
                black_region_image, 
                grid_info
            )
            
            print(f"相交的网格数: {len(cells)}")
        """
        # ============================================================
        # 参数验证
        # ============================================================
        if black_region_image is None or grid_info is None:
            return None, None, None
        
        if 'cells' not in grid_info:
            print("grid_info缺少'cells'信息")
            return None, None, None
        
        try:
            # ============================================================
            # 步骤1: 将图像转换为灰度图并二值化
            # ============================================================
            gray = cv2.cvtColor(black_region_image, cv2.COLOR_BGR2GRAY)
            
            # 二值化：黑色区域（值<128）设为255，其他设为0
            _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
            
            # ============================================================
            # 步骤2: 创建输出图像（白色背景）
            # ============================================================
            image_height = grid_info['image_height']
            image_width = grid_info['image_width']
            result_image = np.ones((image_height, image_width, 3), dtype=np.uint8) * 255
            
            # ============================================================
            # 步骤3: 遍历每个网格，检查是否与黑色区域相交
            # ============================================================
            intersecting_cells = []  # 存储有交集的网格索引
            intersecting_rects = []  # 存储有交集的网格矩形
            
            for idx, cell in enumerate(grid_info['cells']):
                (x1, y1), (x2, y2) = cell
                
                # 提取网格区域的二值图像
                grid_region = binary[y1:y2, x1:x2]
                
                # 检查该网格区域是否有黑色像素（值为255）
                if np.any(grid_region > 0):
                    # 有交集：记录该网格
                    intersecting_cells.append(idx)
                    intersecting_rects.append(((x1, y1), (x2, y2)))
                    
                    # 将该网格填充为黑色
                    cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 0, 0), -1)
            
            # ============================================================
            # 步骤4: 提取整体轮廓
            # ============================================================
            # 将结果图像转换为灰度图
            result_gray = cv2.cvtColor(result_image, cv2.COLOR_BGR2GRAY)
            
            # 二值化
            _, result_binary = cv2.threshold(result_gray, 128, 255, cv2.THRESH_BINARY_INV)
            
            # 查找轮廓
            contours, _ = cv2.findContours(result_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 找到最大的轮廓（整体轮廓）
            if len(contours) > 0:
                # 合并所有轮廓或选择最大的
                if len(contours) == 1:
                    contour = contours[0]
                else:
                    # 如果有多个轮廓，找到最大的
                    contour = max(contours, key=cv2.contourArea)
                
                # 简化轮廓
                epsilon = 0.001 * cv2.arcLength(contour, True)
                contour = cv2.approxPolyDP(contour, epsilon, True)
                
                # 转换为标准格式 [(x1, y1), (x2, y2), ...]
                contour = contour.reshape(-1, 2)
            else:
                contour = None
            
            return result_image, contour, intersecting_cells
            
        except Exception as e:
            print(f"查找相交网格时出错: {str(e)}")
            return None, None, None

"done"

    





























