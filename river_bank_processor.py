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
    
    def process_with_noise(self, image, picture_processor=None, 
                           num_mid_points=3,
                           min_segment_length=50,
                           max_segment_length=200,
                           segment_uniformity=0.5,
                           offset_min=-30,
                           offset_max=30,
                           distance_weight=1.0,
                           grid_width=50):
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
                print("错误：中心线扰动失败")
                return image
            
            print(f"✓ 中心线扰动完成")
            print(f"  - 扰动后点数: {len(perturbed_center_line)}")
            
            # ========================================================
            # 步骤3: 根据扰动后的中心线重新生成上下边界
            # ========================================================
            print(f"\n[步骤3/6] 重新生成上下边界...")
            print(f"  - 距离加权: {distance_weight}")
            
            new_upper_boundary, new_lower_boundary = picture_processor.regenerate_boundaries_from_perturbed_center(
                upper_boundary,
                center_line,
                lower_boundary,
                perturbed_center_line,
                distance_weight=distance_weight
            )
            
            if new_upper_boundary is None or new_lower_boundary is None:
                print("错误：边界重新生成失败")
                return image
            
            print(f"✓ 边界重新生成完成")
            print(f"  - 新上边界点数: {len(new_upper_boundary)}")
            print(f"  - 新下边界点数: {len(new_lower_boundary)}")
            
            # ========================================================
            # 步骤4: 生成黑色河流区域
            # ========================================================
            print(f"\n[步骤4/6] 生成黑色河流区域...")
            
            black_region_image = picture_processor.generate_river_region_from_boundaries(
                new_upper_boundary,
                new_lower_boundary,
                image_width=image.shape[1],
                image_height=image.shape[0]
            )
            
            if black_region_image is None:
                print("错误：河流区域生成失败")
                return image
            
            print(f"✓ 黑色河流区域生成完成")
            print(f"  - 图像尺寸: {black_region_image.shape[1]}×{black_region_image.shape[0]}")
            
            # ========================================================
            # 步骤5: 创建网格
            # ========================================================
            print(f"\n[步骤5/6] 创建网格...")
            print(f"  - 网格宽度: {grid_width}像素")
            
            grid_image, grid_info = picture_processor.create_grid_on_image(
                black_region_image,
                grid_width=grid_width
            )
            
            if grid_image is None or grid_info is None:
                print("错误：网格创建失败")
                return black_region_image
            
            print(f"✓ 网格创建完成")
            print(f"  - 网格行数: {grid_info['rows']}")
            print(f"  - 网格列数: {grid_info['cols']}")
            print(f"  - 总网格数: {len(grid_info['cells'])}")
            
            # ========================================================
            # 步骤6: 找到相交网格并生成最终区域
            # ========================================================
            print(f"\n[步骤6/6] 网格化处理...")
            
            result_image, contour, intersecting_cells = picture_processor.find_intersecting_grids_and_create_region(
                black_region_image,
                grid_info
            )
            
            if result_image is None:
                print("错误：网格化处理失败")
                return black_region_image
            
            print(f"✓ 网格化处理完成")
            print(f"  - 相交网格数: {len(intersecting_cells)}")
            print(f"  - 覆盖率: {len(intersecting_cells)/len(grid_info['cells'])*100:.1f}%")
            
            if contour is not None:
                print(f"  - 轮廓点数: {len(contour)}")
            
            # ========================================================
            # 完成
            # ========================================================
            print("\n" + "=" * 60)
            print("处理流程完成！")
            print("=" * 60)
            
            return result_image
            
        except Exception as e:
            print(f"噪声扰动处理时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return image
    
    def process_with_smooth(self, image):
        """
        使用贝塞尔平滑法处理图像
        =========================
        接受右侧画框中的图像，提取河流边界，应用贝塞尔平滑算法，
        返回处理后的图像。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        
        TODO: 实现完整的图像处理流程
        """
        # 占位实现：直接返回输入图像
        return image
    
    def process_with_fractal(self, image):
        """
        使用分形细分法处理图像
        =======================
        接受右侧画框中的图像，提取河流边界，应用分形细分算法，
        返回处理后的图像。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        
        TODO: 实现完整的图像处理流程
        """
        # 占位实现：直接返回输入图像
        return image
    
    def process_with_erosion(self, image):
        """
        使用侵蚀模拟法处理图像
        =======================
        接受右侧画框中的图像，提取河流边界，应用侵蚀模拟算法，
        返回处理后的图像。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        
        TODO: 实现完整的图像处理流程
        """
        # 占位实现：直接返回输入图像
        return image
    
    def process_with_mixed(self, image):
        """
        使用混合方法处理图像
        =====================
        接受右侧画框中的图像，提取河流边界，应用混合算法（综合多种方法），
        返回处理后的图像。
        
        参数：
            image (np.ndarray): 输入图像（OpenCV格式，BGR）
        
        返回：
            np.ndarray: 处理后的图像（OpenCV格式，BGR）
        
        TODO: 实现完整的图像处理流程
        """
        # 占位实现：直接返回输入图像
        return image
