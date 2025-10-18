"""
河岸处理模块
用于将直线河岸处理为自然河岸的各种算法
"""

import numpy as np
import cv2
from scipy.interpolate import splprep, splev
import random

class RiverBankProcessor:
    """河岸处理器类"""
    
    def __init__(self):
        """初始化河岸处理器"""
        self.noise_scale = 0.1
        self.noise_octaves = 4
        self.smoothness = 0.3
        self.fractal_iterations = 3
        self.fractal_randomness = 0.5
        self.erosion_iterations = 50
        self.erosion_strength = 0.1
    
    def set_parameters(self, **kwargs):
        """设置处理参数"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    def add_noise_perturbation(self, points, scale=None, octaves=None):
        """
        噪声扰动法 - 为边界点添加随机噪声
        
        Args:
            points: 边界点数组 (N, 2)
            scale: 噪声缩放因子
            octaves: 噪声八度数
            
        Returns:
            添加噪声后的点数组
        """
        if scale is None:
            scale = self.noise_scale
        if octaves is None:
            octaves = self.noise_octaves
            
        noisy_points = []
        
        for i, (x, y) in enumerate(points):
            # 使用简单的伪随机噪声
            noise_x = self._simple_noise(i * scale) * 10
            noise_y = self._simple_noise(i * scale + 1000) * 10
            noisy_points.append([x + noise_x, y + noise_y])
        
        return np.array(noisy_points)
    
    def _simple_noise(self, x):
        """简单的噪声函数"""
        return np.sin(x * 0.1) * np.cos(x * 0.07) * np.sin(x * 0.13)
    
    def smooth_with_bezier(self, points, smoothness=None):
        """
        贝塞尔曲线平滑法 - 使用样条曲线平滑边界
        
        Args:
            points: 边界点数组 (N, 2)
            smoothness: 平滑度参数
            
        Returns:
            平滑后的点数组
        """
        if smoothness is None:
            smoothness = self.smoothness
            
        if len(points) < 3:
            return points
            
        try:
            # 参数化曲线
            tck, u = splprep([points[:, 0], points[:, 1]], s=smoothness)
            
            # 生成更多点使曲线更平滑
            u_new = np.linspace(0, 1, len(points) * 2)
            smooth_points = splev(u_new, tck)
            return np.column_stack(smooth_points)
        except:
            # 如果样条插值失败，返回原始点
            return points
    
    def fractal_subdivision(self, points, iterations=None, randomness=None):
        """
        分形细分法 - 使用分形细分创建自然边界
        
        Args:
            points: 边界点数组 (N, 2)
            iterations: 细分迭代次数
            randomness: 随机性强度
            
        Returns:
            细分后的点数组
        """
        if iterations is None:
            iterations = self.fractal_iterations
        if randomness is None:
            randomness = self.fractal_randomness
            
        current_points = points.copy().astype(float)
        
        for _ in range(iterations):
            new_points = []
            for i in range(len(current_points) - 1):
                p1 = current_points[i]
                p2 = current_points[i + 1]
                
                # 中点
                mid_x = (p1[0] + p2[0]) / 2
                mid_y = (p1[1] + p2[1]) / 2
                
                # 添加随机偏移
                offset_x = np.random.normal(0, randomness * 5)
                offset_y = np.random.normal(0, randomness * 5)
                
                new_points.append(p1)
                new_points.append([mid_x + offset_x, mid_y + offset_y])
            
            new_points.append(current_points[-1])
            current_points = np.array(new_points)
        
        return current_points
    
    def simulate_erosion(self, points, iterations=None, erosion_strength=None):
        """
        侵蚀模拟法 - 模拟河流侵蚀过程
        
        Args:
            points: 边界点数组 (N, 2)
            iterations: 侵蚀迭代次数
            erosion_strength: 侵蚀强度
            
        Returns:
            侵蚀后的点数组
        """
        if iterations is None:
            iterations = self.erosion_iterations
        if erosion_strength is None:
            erosion_strength = self.erosion_strength
            
        current_points = points.copy().astype(float)
        
        for _ in range(iterations):
            for i in range(1, len(current_points) - 1):
                # 计算局部曲率
                prev_point = current_points[i-1]
                curr_point = current_points[i]
                next_point = current_points[i+1]
                
                # 计算侵蚀方向（垂直于河流方向）
                river_dir = next_point - prev_point
                if np.linalg.norm(river_dir) > 0:
                    perpendicular = np.array([-river_dir[1], river_dir[0]])
                    perpendicular = perpendicular / np.linalg.norm(perpendicular)
                    
                    # 添加侵蚀偏移
                    erosion_offset = perpendicular * np.random.normal(0, erosion_strength)
                    current_points[i] += erosion_offset
        
        return current_points
    
    def create_natural_river_bank(self, boundary_points, method='mixed'):
        """
        创建自然河岸的综合方法
        
        Args:
            boundary_points: 原始边界点数组 (N, 2)
            method: 处理方法 ('noise', 'smooth', 'fractal', 'erosion', 'mixed')
            
        Returns:
            自然化后的边界点数组
        """
        if len(boundary_points) < 2:
            return boundary_points
            
        if method == 'noise':
            return self.add_noise_perturbation(boundary_points)
        elif method == 'smooth':
            return self.smooth_with_bezier(boundary_points)
        elif method == 'fractal':
            return self.fractal_subdivision(boundary_points)
        elif method == 'erosion':
            return self.simulate_erosion(boundary_points)
        elif method == 'mixed':
            # 混合方法：噪声 + 平滑 + 分形 + 轻微侵蚀
            # 1. 添加噪声扰动
            noisy_points = self.add_noise_perturbation(boundary_points, scale=0.05, octaves=3)
            
            # 2. 使用贝塞尔曲线平滑
            smooth_points = self.smooth_with_bezier(noisy_points, smoothness=0.2)
            
            # 3. 添加细节分形
            detailed_points = self.fractal_subdivision(smooth_points, iterations=2, randomness=0.3)
            
            # 4. 轻微侵蚀模拟
            natural_points = self.simulate_erosion(detailed_points, iterations=20, erosion_strength=0.05)
            
            return natural_points
        else:
            return boundary_points
    
    def process_river_banks(self, upper_points, lower_points, method='mixed'):
        """
        处理上下两条河岸
        
        Args:
            upper_points: 上河岸点数组
            lower_points: 下河岸点数组
            method: 处理方法
            
        Returns:
            (处理后的上河岸, 处理后的下河岸)
        """
        processed_upper = upper_points
        processed_lower = lower_points
        
        if len(upper_points) >= 2:
            processed_upper = self.create_natural_river_bank(upper_points, method)
        
        if len(lower_points) >= 2:
            processed_lower = self.create_natural_river_bank(lower_points, method)
        
        return processed_upper, processed_lower

# 便捷函数
def create_river_bank_processor(**kwargs):
    """创建河岸处理器实例"""
    processor = RiverBankProcessor()
    processor.set_parameters(**kwargs)
    return processor

def naturalize_river_banks(upper_points, lower_points, method='mixed', **kwargs):
    """便捷函数：自然化河岸"""
    processor = create_river_bank_processor(**kwargs)
    return processor.process_river_banks(upper_points, lower_points, method)
