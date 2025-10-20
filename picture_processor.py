"""
图片处理模块
用于提取黑色区域边界并进行河岸自然化处理
"""

import cv2
import numpy as np
from tkinter import messagebox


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
    
    def extract_black_boundaries_with_naturalization(self, image, naturalize_enabled=True, method='mixed'):
        """
        提取黑色区域边界并可选地进行河岸自然化
        
        Args:
            image: 输入图片（OpenCV格式）
            naturalize_enabled: 是否启用河岸自然化
            method: 河岸处理方法
            
        Returns:
            处理后的图片
        """
        # 转换为灰度图像
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 定义黑色阈值（纯黑色或接近黑色）
        _, black_mask = cv2.threshold(gray, self.black_threshold, 255, cv2.THRESH_BINARY_INV)
        
        # 形态学操作，去除噪声
        kernel = np.ones((5,5), np.uint8)
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel)
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 创建输出图像（黑色背景）
        output_image = np.zeros_like(image)
        
        # 为每个黑色区域绘制边界
        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
                
            # 简化轮廓
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # 绘制轮廓
            cv2.drawContours(output_image, [approx], -1, (0, 255, 0), 2)
            
            # 提取上下两条边界线
            if len(approx) >= 4:
                # 按y坐标排序轮廓点
                sorted_points = sorted(approx.reshape(-1, 2), key=lambda x: x[1])
                
                # 提取上半部分和下半部分的点
                mid_y = (sorted_points[0][1] + sorted_points[-1][1]) // 2
                
                upper_points = [p for p in sorted_points if p[1] <= mid_y]
                lower_points = [p for p in sorted_points if p[1] > mid_y]
                
                # 处理河岸自然化
                if naturalize_enabled and len(upper_points) >= 2 and len(lower_points) >= 2:
                    # 使用河岸处理器进行自然化
                    upper_points, lower_points = self.bank_processor.process_river_banks(
                        np.array(upper_points), np.array(lower_points), method
                    )
                
                # 绘制上边界线
                if len(upper_points) >= 2:
                    upper_points = np.array(upper_points)
                    upper_points = upper_points[upper_points[:, 0].argsort()]
                    for i in range(len(upper_points) - 1):
                        pt1 = (int(upper_points[i][0]), int(upper_points[i][1]))
                        pt2 = (int(upper_points[i+1][0]), int(upper_points[i+1][1]))
                        cv2.line(output_image, pt1, pt2, (255, 0, 0), 3)
                
                # 绘制下边界线
                if len(lower_points) >= 2:
                    lower_points = np.array(lower_points)
                    lower_points = lower_points[lower_points[:, 0].argsort()]
                    for i in range(len(lower_points) - 1):
                        pt1 = (int(lower_points[i][0]), int(lower_points[i][1]))
                        pt2 = (int(lower_points[i+1][0]), int(lower_points[i+1][1]))
                        cv2.line(output_image, pt1, pt2, (0, 0, 255), 3)
        
        return output_image
    
    def process_image(self, original_image, result_canvas, method_var, is_drawing_mode, finish_drawing_mode_func, display_func):
        """
        处理图片的主函数
        
        Args:
            original_image: 原始图片
            result_canvas: 结果画布
            method_var: 处理方法变量
            is_drawing_mode: 是否正在绘制
            finish_drawing_mode_func: 完成绘制模式的函数，返回生成的图像
            display_func: 显示函数
            
        Returns:
            处理后的图片，如果失败则返回None
        """
        # 如果正在绘制模式，自动结束绘制并获取生成的图像
        if is_drawing_mode:
            generated_image = finish_drawing_mode_func()
            # 如果成功生成图像，使用生成的图像
            if generated_image is not None:
                original_image = generated_image
        
        if original_image is None:
            messagebox.showwarning("警告", "请先选择一张图片或绘制河流")
            return None
        
        try:
            # 获取参数
            method = method_var.get()
            
            # 处理图片（使用默认参数，始终启用河岸自然化）
            processed_image = self.extract_black_boundaries_with_naturalization(
                original_image, True, method
            )
            
            # 显示结果到画布
            display_func(processed_image, result_canvas)
            
            return processed_image
            
        except Exception as e:
            messagebox.showerror("错误", f"处理图片时出错: {str(e)}")
            return None

