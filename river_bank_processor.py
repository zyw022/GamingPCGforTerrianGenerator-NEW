"""
河岸处理模块
================
本模块提供了多种算法，用于根据河流的形状，分析河流的流向，将河流的河岸处理为自然逼真的形态，
且确定河流中石头的摆放

主要功能：

"""

import numpy as np
import cv2
from scipy.interpolate import splprep, splev
import random

class RiverBankProcessor:
   
    def __init__(self):
        """
        初始化河岸处理器
        ================
        设置所有算法的默认参数。这些参数经过调优，
        可以产生较好的自然河岸效果。
        
        默认参数说明：
            - noise_scale: 0.1 - 适中的噪声频率
            - noise_octaves: 4 - 4层噪声叠加
            - smoothness: 0.3 - 中等平滑度
            - fractal_iterations: 3 - 3次分形细分
            - fractal_randomness: 0.5 - 中等随机强度
            - erosion_iterations: 50 - 50次侵蚀迭代
            - erosion_strength: 0.1 - 较小的侵蚀强度
        """
        self.noise_scale = 0.1              # 噪声缩放因子：控制噪声的频率
        self.noise_octaves = 4              # 噪声八度数：用于多层次噪声
        self.smoothness = 0.3               # 平滑度：值越小越平滑
        self.fractal_iterations = 3         # 分形迭代次数：控制细节层次
        self.fractal_randomness = 0.5       # 分形随机性：控制自然变化
        self.erosion_iterations = 50        # 侵蚀迭代次数：模拟侵蚀时长
        self.erosion_strength = 0.1         # 侵蚀强度：每次侵蚀的偏移量
    
    def set_parameters(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
 # ========================================================================
    # 图像处理函数（接受图像输入，返回处理后的图像）
    # ========================================================================
    
    def process_with_noise(self, 
                           image,                      # 输入图像（finish_drawing_mode获得的左侧图像）
                           picture_processor=None,     # 图片处理器实例（必需）
                           num_mid_points=2,           # 中心线扰动：内部控制点数量
                           min_segment_length=120,      # 中心线扰动：最小线段长度（像素）
                           max_segment_length=200,     # 中心线扰动：最大线段长度（像素）
                           segment_uniformity=0.6,     # 中心线扰动：线段均匀度[0,1]
                           offset_min=-30,             # 中心线扰动：法线偏移最小值（像素）
                           offset_max=50,              # 中心线扰动：法线偏移最大值（像素）
                           distance_weight=1.0,        # 边界重生成：距离加权系数（河流宽度倍数）
                           grid_width=5):             # 网格化：网格宽度（像素）
        """
        使用噪声扰动法处理图像（完整流程）
        ====================================
        接受finish_drawing_mode获得的左侧图像，通过一系列处理生成自然河流区域。
        
        处理流程：
            1. 提取河流边界（上边界、中心线、下边界）
            2. 对中心线进行扰动处理
            3. 根据扰动后的中心线重新生成上下边界
            4. 生成黑色河流区域
            5. 应用网格化处理
            6. 输出网格化后的黑色区域
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
            picture_processor (PictureProcessor): 图片处理器实例
            
            # 中心线扰动参数
            num_mid_points (int): 内部控制点数量，默认3
            min_segment_length (int): 最小线段长度，默认50
            max_segment_length (int): 最大线段长度，默认200
            segment_uniformity (float): 线段均匀度[0,1]，默认0.5
            offset_min (float): 法线偏移最小值，默认-30
            offset_max (float): 法线偏移最大值，默认30
            
            # 边界重生成参数
            distance_weight (float): 距离加权系数，默认1.0
            
            # 网格化参数
            grid_width (int): 网格宽度（像素），默认50
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        """
        if image is None:
            return None
        
        # 如果没有提供picture_processor，直接返回原图
        if picture_processor is None:
            print("错误：需要提供picture_processor实例")
            return image
        
        try:
            print("=" * 60)
            print("开始噪声扰动法处理流程")
            print("=" * 60)
            
            # ========================================================
            # 步骤1: 提取河流边界
            # ========================================================
            print("\n[步骤1/6] 提取河流边界...")
            upper_boundary, center_line, lower_boundary = picture_processor.extract_river_boundaries(image)
            
            if upper_boundary is None or center_line is None or lower_boundary is None:
                print("错误：未能提取到河流边界")
                return image
            
            print(f"✓ 成功提取边界")
            print(f"  - 上边界点数: {len(upper_boundary)}")
            print(f"  - 中心线点数: {len(center_line)}")
            print(f"  - 下边界点数: {len(lower_boundary)}")
            
            # ========================================================
            # 步骤2: 对中心线进行扰动处理
            # ========================================================
            print(f"\n[步骤2/6] 扰动中心线...")
            print(f"  - 内部点数: {num_mid_points}")
            print(f"  - 偏移范围: [{offset_min}, {offset_max}]")
            print(f"  - 均匀度: {segment_uniformity}")
            
            perturbed_center_line = picture_processor.perturb_centerline_with_normal(
                center_line,
                num_mid_points=num_mid_points,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                segment_uniformity=segment_uniformity,
                offset_min=offset_min,
                offset_max=offset_max
            )
            
            if perturbed_center_line is None:
                return image
            
            # 步骤3: 根据扰动后的中心线重新生成上下边界
            new_upper_boundary, new_lower_boundary = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper_boundary,
                center_line,
                lower_boundary,
                perturbed_center_line,
                distance_weight=distance_weight
            )
            
            if new_upper_boundary is None or new_lower_boundary is None:
                return image
            
            # 步骤4: 生成黑色河流区域
            black_region_image = picture_processor.generate_river_region_from_boundaries(
                new_upper_boundary,
                new_lower_boundary,
                image_width=image.shape[1],
                image_height=image.shape[0]
            )
            
            if black_region_image is None:
                return image
            
            # 步骤5: 创建网格
            grid_image, grid_info = picture_processor.create_grid_on_image(
                black_region_image,
                grid_width=grid_width
            )
            
            if grid_image is None or grid_info is None:
                return black_region_image
            
            # 步骤6: 找到相交网格并生成最终区域
            result_image, contour, intersecting_cells = picture_processor.find_intersecting_grids_and_create_region(
                black_region_image,
                grid_info
            )
            
            if result_image is None:
                return black_region_image
            
            return result_image
            
        except Exception as e:
            return image
    
    def process_with_boundary(self, image, picture_processor=None):
        """
        输出边界与中心线
        ================
        提取黑色区域的上边界、中心线、下边界，并以不同颜色显示。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
            picture_processor (PictureProcessor): 图片处理器实例
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        """
        if image is None or picture_processor is None:
            return image
        
        try:
            # 提取河流边界
            upper_boundary, center_line, lower_boundary = picture_processor.extract_river_boundaries(image)
            
            # 检查提取结果（只需要upper_boundary和center_line不为None即可）
            if upper_boundary is None or center_line is None:
                return image
            
            # 创建白色背景
            output_image = np.ones_like(image) * 255
            
            # 绘制上边界（一侧边界，蓝色）
            if len(upper_boundary) > 1:
                for i in range(len(upper_boundary) - 1):
                    cv2.line(output_image, tuple(upper_boundary[i]), tuple(upper_boundary[i+1]), (255, 0, 0), 2)
            
            # 绘制下边界（另一侧边界，红色）
            if lower_boundary is not None and len(lower_boundary) > 1:
                for i in range(len(lower_boundary) - 1):
                    cv2.line(output_image, tuple(lower_boundary[i]), tuple(lower_boundary[i+1]), (0, 0, 255), 2)
            
            # 绘制中心线（绿色）
            if len(center_line) > 1:
                for i in range(len(center_line) - 1):
                    cv2.line(output_image, tuple(center_line[i]), tuple(center_line[i+1]), (0, 255, 0), 2)
            
            return output_image
            
        except Exception as e:
            return image
    
    def process_with_bezier(self, image, picture_processor=None, bezier_degree=2, num_points=100, 
                            distance_weight=1.0, grid_width=10,
                            num_mid_points=3, min_segment_length=50, max_segment_length=200,
                            segment_uniformity=0.5, offset_min=-50, offset_max=80):
        """
        像素-贝塞尔曲线
        ================
        使用贝塞尔曲线平滑中心线，生成流畅的河流形态。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
            picture_processor (PictureProcessor): 图片处理器实例
            bezier_degree (int): 贝塞尔曲线次数，默认3（三次贝塞尔）
            num_points (int): 输出曲线采样点数，默认100
            distance_weight (float): 距离加权系数，默认1.0
            grid_width (int): 网格宽度（像素），默认10
            
            # 扰动中心线参数（新增）
            num_mid_points (int): 内部控制点数量，默认3
            min_segment_length (int): 最小线段长度，默认50
            max_segment_length (int): 最大线段长度，默认200
            segment_uniformity (float): 线段均匀度[0,1]，默认0.5
            offset_min (float): 法线偏移最小值，默认-30
            offset_max (float): 法线偏移最大值，默认30
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        """
        if image is None or picture_processor is None:
            return image
        
        try:
            print("=" * 60)
            print("开始贝塞尔曲线处理")
            print("=" * 60)
            
            # 步骤1: 提取河流边界
            print("\n[步骤1/5] 提取河流边界...")
            upper_boundary, center_line, lower_boundary = picture_processor.extract_river_boundaries(image)
            
            if upper_boundary is None or center_line is None or lower_boundary is None:
                print("错误：边界提取失败")
                return image
            
            print(f"✓ 边界提取成功")
            print(f"  - 原始中心线点数: {len(center_line)}")
            
            # 步骤1.5: 扰动中心线（新增步骤）
            print("\n[步骤1.5/5] 扰动中心线...")
            perturbed_center_line = picture_processor.perturb_centerline_with_normal(
                center_line,
                num_mid_points=num_mid_points,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                segment_uniformity=segment_uniformity,
                offset_min=offset_min,
                offset_max=offset_max
            )
            
            if perturbed_center_line is None or len(perturbed_center_line) < 2:
                print("警告：中心线扰动失败，使用原始中心线")
                perturbed_center_line = center_line
            else:
                print(f"✓ 中心线扰动成功")
                print(f"  - 扰动后中心线点数: {len(perturbed_center_line)}")
                print(f"  - 内部控制点数量: {num_mid_points}")
                print(f"  - 法线偏移范围: [{offset_min}, {offset_max}]")
            
            # 步骤2: 使用贝塞尔曲线平滑扰动后的中心线
            print("\n[步骤2/5] 使用贝塞尔曲线平滑中心线...")
            smoothed_center_line = picture_processor.smooth_centerline_bezier(
                perturbed_center_line,  # 使用扰动后的中心线
                bezier_degree=bezier_degree,
                num_points=num_points
            )
            
            if smoothed_center_line is None or len(smoothed_center_line) < 2:
                print("错误：中心线平滑失败")
                return image
            
            print(f"✓ 中心线平滑成功")
            print(f"  - 平滑后中心线点数: {len(smoothed_center_line)}")
            
            # 步骤3: 根据平滑后的中心线重新生成上下边界
            print("\n[步骤3/5] 根据平滑中心线重新生成上下边界...")
            new_upper_boundary, new_lower_boundary = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper_boundary,
                center_line,
                lower_boundary,
                smoothed_center_line,
                distance_weight=distance_weight
            )
            
            if new_upper_boundary is None or new_lower_boundary is None:
                print("错误：边界重新生成失败")
                return image
            
            print(f"✓ 边界重新生成成功")
            print(f"  - 新上边界点数: {len(new_upper_boundary)}")
            print(f"  - 新下边界点数: {len(new_lower_boundary)}")
            
            # 步骤4: 生成黑色河流区域
            print("\n[步骤4/5] 生成河流区域...")
            black_region_image = picture_processor.generate_river_region_from_boundaries(
                new_upper_boundary,
                new_lower_boundary,
                image_width=image.shape[1],
                image_height=image.shape[0]
            )
            
            if black_region_image is None:
                print("错误：河流区域生成失败")
                return image
            
            print(f"✓ 河流区域生成成功")
            
            # 步骤5: 创建网格
            print("\n[步骤5/5] 创建网格并生成最终区域...")
            grid_image, grid_info = picture_processor.create_grid_on_image(
                black_region_image,
                grid_width=grid_width
            )
            
            if grid_image is None or grid_info is None:
                print("警告：网格创建失败，返回河流区域")
                return black_region_image
            
            # 步骤6: 找到相交网格并生成最终区域
            result_image, contour, intersecting_cells = picture_processor.find_intersecting_grids_and_create_region(
                black_region_image,
                grid_info
            )
            
            if result_image is None:
                print("警告：最终区域生成失败，返回河流区域")
                return black_region_image
            
            print(f"✓ 最终区域生成成功")
            print(f"  - 相交网格数: {len(intersecting_cells) if intersecting_cells else 0}")
            print("=" * 60)
            
            return result_image
            
        except Exception as e:
            print(f"错误：贝塞尔曲线处理失败 - {str(e)}")
            import traceback
            traceback.print_exc()
            return image
    
    def process_with_cubic_spline(self, image, picture_processor=None, smoothing_factor=0, num_points=100,
                                  distance_weight=1.0, grid_width=10,
                                  num_mid_points=3, min_segment_length=50, max_segment_length=200,
                                  segment_uniformity=0.5, offset_min=-50, offset_max=80):
        """
        像素-三次样条插值
        ==================
        使用三次样条插值生成平滑曲线。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
            picture_processor (PictureProcessor): 图片处理器实例
            smoothing_factor (float): 平滑因子，默认0（精确插值）
            num_points (int): 输出曲线采样点数，默认100
            distance_weight (float): 距离加权系数，默认1.0
            grid_width (int): 网格宽度（像素），默认10
            
            # 扰动中心线参数（新增）
            num_mid_points (int): 内部控制点数量，默认3
            min_segment_length (int): 最小线段长度，默认50
            max_segment_length (int): 最大线段长度，默认200
            segment_uniformity (float): 线段均匀度[0,1]，默认0.5
            offset_min (float): 法线偏移最小值，默认50
            offset_max (float): 法线偏移最大值，默认100
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        """
        if image is None or picture_processor is None:
            return image
        
        try:
            print("=" * 60)
            print("开始三次样条插值处理")
            print("=" * 60)
            
            # 步骤1: 提取河流边界
            print("\n[步骤1/5] 提取河流边界...")
            upper_boundary, center_line, lower_boundary = picture_processor.extract_river_boundaries(image)
            
            if upper_boundary is None or center_line is None or lower_boundary is None:
                print("错误：边界提取失败")
                return image
            
            print(f"✓ 边界提取成功")
            print(f"  - 原始中心线点数: {len(center_line)}")
            
            # 步骤1.5: 扰动中心线（新增步骤）
            print("\n[步骤1.5/5] 扰动中心线...")
            perturbed_center_line = picture_processor.perturb_centerline_with_normal(
                center_line,
                num_mid_points=num_mid_points,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                segment_uniformity=segment_uniformity,
                offset_min=offset_min,
                offset_max=offset_max
            )
            
            if perturbed_center_line is None or len(perturbed_center_line) < 2:
                print("警告：中心线扰动失败，使用原始中心线")
                perturbed_center_line = center_line
            else:
                print(f"✓ 中心线扰动成功")
                print(f"  - 扰动后中心线点数: {len(perturbed_center_line)}")
                print(f"  - 内部控制点数量: {num_mid_points}")
                print(f"  - 法线偏移范围: [{offset_min}, {offset_max}]")
            
            # 步骤2: 使用三次样条插值平滑扰动后的中心线
            print("\n[步骤2/5] 使用三次样条插值平滑中心线...")
            smoothed_center_line = picture_processor.smooth_centerline_cubic_spline(
                perturbed_center_line,  # 使用扰动后的中心线
                smoothing_factor=smoothing_factor,
                num_points=num_points
            )
            
            if smoothed_center_line is None or len(smoothed_center_line) < 2:
                print("错误：中心线平滑失败")
                return image
            
            print(f"✓ 中心线平滑成功")
            print(f"  - 平滑后中心线点数: {len(smoothed_center_line)}")
            
            # 步骤3: 根据平滑后的中心线重新生成上下边界
            print("\n[步骤3/5] 根据平滑中心线重新生成上下边界...")
            new_upper_boundary, new_lower_boundary = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper_boundary,
                center_line,
                lower_boundary,
                smoothed_center_line,
                distance_weight=distance_weight
            )
            
            if new_upper_boundary is None or new_lower_boundary is None:
                print("错误：边界重新生成失败")
                return image
            
            print(f"✓ 边界重新生成成功")
            print(f"  - 新上边界点数: {len(new_upper_boundary)}")
            print(f"  - 新下边界点数: {len(new_lower_boundary)}")
            
            # 步骤4: 生成黑色河流区域
            print("\n[步骤4/5] 生成河流区域...")
            black_region_image = picture_processor.generate_river_region_from_boundaries(
                new_upper_boundary,
                new_lower_boundary,
                image_width=image.shape[1],
                image_height=image.shape[0]
            )
            
            if black_region_image is None:
                print("错误：河流区域生成失败")
                return image
            
            print(f"✓ 河流区域生成成功")
            
            # 步骤5: 创建网格
            print("\n[步骤5/5] 创建网格并生成最终区域...")
            grid_image, grid_info = picture_processor.create_grid_on_image(
                black_region_image,
                grid_width=grid_width
            )
            
            if grid_image is None or grid_info is None:
                print("警告：网格创建失败，返回河流区域")
                return black_region_image
            
            # 步骤6: 找到相交网格并生成最终区域
            result_image, contour, intersecting_cells = picture_processor.find_intersecting_grids_and_create_region(
                black_region_image,
                grid_info
            )
            
            if result_image is None:
                print("警告：最终区域生成失败，返回河流区域")
                return black_region_image
            
            print(f"✓ 最终区域生成成功")
            print(f"  - 相交网格数: {len(intersecting_cells) if intersecting_cells else 0}")
            print("=" * 60)
            
            return result_image
            
        except Exception as e:
            print(f"错误：三次样条插值处理失败 - {str(e)}")
            import traceback
            traceback.print_exc()
            return image
    
    def process_with_moving_average(self, image, picture_processor=None, window_size=5,
                                   distance_weight=1.0, grid_width=10,
                                   num_mid_points=3, min_segment_length=50, max_segment_length=200,
                                   segment_uniformity=0.5, offset_min=-50, offset_max=50):
        """
        像素-移动平均
        ==============
        使用移动平均算法对中心线进行平滑处理。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
            picture_processor (PictureProcessor): 图片处理器实例
            window_size (int): 滑动窗口大小，默认5
            distance_weight (float): 距离加权系数，默认1.0
            grid_width (int): 网格宽度（像素），默认10
            
            # 扰动中心线参数（新增）
            num_mid_points (int): 内部控制点数量，默认3
            min_segment_length (int): 最小线段长度，默认50
            max_segment_length (int): 最大线段长度，默认200
            segment_uniformity (float): 线段均匀度[0,1]，默认0.5
            offset_min (float): 法线偏移最小值，默认50
            offset_max (float): 法线偏移最大值，默认100
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        """
        if image is None or picture_processor is None:
            return image
        
        try:
            print("=" * 60)
            print("开始移动平均处理")
            print("=" * 60)
            
            # 步骤1: 提取河流边界
            print("\n[步骤1/5] 提取河流边界...")
            upper_boundary, center_line, lower_boundary = picture_processor.extract_river_boundaries(image)
            
            if upper_boundary is None or center_line is None or lower_boundary is None:
                print("错误：边界提取失败")
                return image
            
            print(f"✓ 边界提取成功")
            print(f"  - 原始中心线点数: {len(center_line)}")
            
            # 步骤1.5: 扰动中心线（新增步骤）
            print("\n[步骤1.5/5] 扰动中心线...")
            perturbed_center_line = picture_processor.perturb_centerline_with_normal(
                center_line,
                num_mid_points=num_mid_points,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                segment_uniformity=segment_uniformity,
                offset_min=offset_min,
                offset_max=offset_max
            )
            
            if perturbed_center_line is None or len(perturbed_center_line) < 2:
                print("警告：中心线扰动失败，使用原始中心线")
                perturbed_center_line = center_line
            else:
                print(f"✓ 中心线扰动成功")
                print(f"  - 扰动后中心线点数: {len(perturbed_center_line)}")
                print(f"  - 内部控制点数量: {num_mid_points}")
                print(f"  - 法线偏移范围: [{offset_min}, {offset_max}]")
            
            # 步骤2: 使用移动平均平滑扰动后的中心线
            print("\n[步骤2/5] 使用移动平均平滑中心线...")
            smoothed_center_line = picture_processor.smooth_centerline_moving_average(
                perturbed_center_line,  # 使用扰动后的中心线
                window_size=window_size
            )
            
            if smoothed_center_line is None or len(smoothed_center_line) < 2:
                print("错误：中心线平滑失败")
                return image
            
            print(f"✓ 中心线平滑成功")
            print(f"  - 平滑后中心线点数: {len(smoothed_center_line)}")
            
            # 步骤3: 根据平滑后的中心线重新生成上下边界
            print("\n[步骤3/5] 根据平滑中心线重新生成上下边界...")
            new_upper_boundary, new_lower_boundary = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper_boundary,
                center_line,
                lower_boundary,
                smoothed_center_line,
                distance_weight=distance_weight
            )
            
            if new_upper_boundary is None or new_lower_boundary is None:
                print("错误：边界重新生成失败")
                return image
            
            print(f"✓ 边界重新生成成功")
            print(f"  - 新上边界点数: {len(new_upper_boundary)}")
            print(f"  - 新下边界点数: {len(new_lower_boundary)}")
            
            # 步骤4: 生成黑色河流区域
            print("\n[步骤4/5] 生成河流区域...")
            black_region_image = picture_processor.generate_river_region_from_boundaries(
                new_upper_boundary,
                new_lower_boundary,
                image_width=image.shape[1],
                image_height=image.shape[0]
            )
            
            if black_region_image is None:
                print("错误：河流区域生成失败")
                return image
            
            print(f"✓ 河流区域生成成功")
            
            # 步骤5: 创建网格
            print("\n[步骤5/5] 创建网格并生成最终区域...")
            grid_image, grid_info = picture_processor.create_grid_on_image(
                black_region_image,
                grid_width=grid_width
            )
            
            if grid_image is None or grid_info is None:
                print("警告：网格创建失败，返回河流区域")
                return black_region_image
            
            # 步骤6: 找到相交网格并生成最终区域
            result_image, contour, intersecting_cells = picture_processor.find_intersecting_grids_and_create_region(
                black_region_image,
                grid_info
            )
            
            if result_image is None:
                print("警告：最终区域生成失败，返回河流区域")
                return black_region_image
            
            print(f"✓ 最终区域生成成功")
            print(f"  - 相交网格数: {len(intersecting_cells) if intersecting_cells else 0}")
            print("=" * 60)
            
            return result_image
            
        except Exception as e:
            print(f"错误：移动平均处理失败 - {str(e)}")
            import traceback
            traceback.print_exc()
            return image
    
    def process_with_gaussian(self, image, picture_processor=None, sigma=2.0,
                             distance_weight=1.0, grid_width=10,
                             num_mid_points=3, min_segment_length=50, max_segment_length=200,
                             segment_uniformity=0.5, offset_min=-50, offset_max=50):
        """
        像素-高斯滤波
        ==============
        使用高斯滤波器对中心线进行平滑。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
            picture_processor (PictureProcessor): 图片处理器实例
            sigma (float): 高斯核标准差，默认2.0
            distance_weight (float): 距离加权系数，默认1.0
            grid_width (int): 网格宽度（像素），默认10
            
            # 扰动中心线参数（新增）
            num_mid_points (int): 内部控制点数量，默认3
            min_segment_length (int): 最小线段长度，默认50
            max_segment_length (int): 最大线段长度，默认200
            segment_uniformity (float): 线段均匀度[0,1]，默认0.5
            offset_min (float): 法线偏移最小值，默认50
            offset_max (float): 法线偏移最大值，默认100
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        """
        if image is None or picture_processor is None:
            return image
        
        try:
            print("=" * 60)
            print("开始高斯滤波处理")
            print("=" * 60)
            
            # 步骤1: 提取河流边界
            print("\n[步骤1/5] 提取河流边界...")
            upper_boundary, center_line, lower_boundary = picture_processor.extract_river_boundaries(image)
            
            if upper_boundary is None or center_line is None or lower_boundary is None:
                print("错误：边界提取失败")
                return image
            
            print(f"✓ 边界提取成功")
            print(f"  - 原始中心线点数: {len(center_line)}")
            
            # 步骤1.5: 扰动中心线（新增步骤）
            print("\n[步骤1.5/5] 扰动中心线...")
            perturbed_center_line = picture_processor.perturb_centerline_with_normal(
                center_line,
                num_mid_points=num_mid_points,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                segment_uniformity=segment_uniformity,
                offset_min=offset_min,
                offset_max=offset_max
            )
            
            if perturbed_center_line is None or len(perturbed_center_line) < 2:
                print("警告：中心线扰动失败，使用原始中心线")
                perturbed_center_line = center_line
            else:
                print(f"✓ 中心线扰动成功")
                print(f"  - 扰动后中心线点数: {len(perturbed_center_line)}")
                print(f"  - 内部控制点数量: {num_mid_points}")
                print(f"  - 法线偏移范围: [{offset_min}, {offset_max}]")
            
            # 步骤2: 使用高斯滤波平滑扰动后的中心线
            print("\n[步骤2/5] 使用高斯滤波平滑中心线...")
            smoothed_center_line = picture_processor.smooth_centerline_gaussian(
                perturbed_center_line,  # 使用扰动后的中心线
                sigma=sigma
            )
            
            if smoothed_center_line is None or len(smoothed_center_line) < 2:
                print("错误：中心线平滑失败")
                return image
            
            print(f"✓ 中心线平滑成功")
            print(f"  - 平滑后中心线点数: {len(smoothed_center_line)}")
            
            # 步骤3: 根据平滑后的中心线重新生成上下边界
            print("\n[步骤3/5] 根据平滑中心线重新生成上下边界...")
            new_upper_boundary, new_lower_boundary = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper_boundary,
                center_line,
                lower_boundary,
                smoothed_center_line,
                distance_weight=distance_weight
            )
            
            if new_upper_boundary is None or new_lower_boundary is None:
                print("错误：边界重新生成失败")
                return image
            
            print(f"✓ 边界重新生成成功")
            print(f"  - 新上边界点数: {len(new_upper_boundary)}")
            print(f"  - 新下边界点数: {len(new_lower_boundary)}")
            
            # 步骤4: 生成黑色河流区域
            print("\n[步骤4/5] 生成河流区域...")
            black_region_image = picture_processor.generate_river_region_from_boundaries(
                new_upper_boundary,
                new_lower_boundary,
                image_width=image.shape[1],
                image_height=image.shape[0]
            )
            
            if black_region_image is None:
                print("错误：河流区域生成失败")
                return image
            
            print(f"✓ 河流区域生成成功")
            
            # 步骤5: 创建网格
            print("\n[步骤5/5] 创建网格并生成最终区域...")
            grid_image, grid_info = picture_processor.create_grid_on_image(
                black_region_image,
                grid_width=grid_width
            )
            
            if grid_image is None or grid_info is None:
                print("警告：网格创建失败，返回河流区域")
                return black_region_image
            
            # 步骤6: 找到相交网格并生成最终区域
            result_image, contour, intersecting_cells = picture_processor.find_intersecting_grids_and_create_region(
                black_region_image,
                grid_info
            )
            
            if result_image is None:
                print("警告：最终区域生成失败，返回河流区域")
                return black_region_image
            
            print(f"✓ 最终区域生成成功")
            print(f"  - 相交网格数: {len(intersecting_cells) if intersecting_cells else 0}")
            print("=" * 60)
            
            return result_image
            
        except Exception as e:
            print(f"错误：高斯滤波处理失败 - {str(e)}")
            import traceback
            traceback.print_exc()
            return image
