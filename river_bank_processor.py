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
from picture_processor import PictureProcessor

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
        """
        动态设置处理器参数
        ==================
        允许用户在创建处理器后修改算法参数，提供更灵活的控制。
        
        参数：
            **kwargs: 键值对参数，键必须是处理器的有效属性名
            
        使用示例：
            processor.set_parameters(
                noise_scale=0.2,           # 修改噪声缩放
                smoothness=0.5,            # 修改平滑度
                fractal_iterations=5       # 修改分形迭代次数
            )
            
        注意：
            - 只有处理器已有的属性才会被设置
            - 无效的属性名会被自动忽略
            - 不会对参数值进行验证，请确保传入合理的值
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    def add_noise_perturbation(self, points, scale=None, octaves=None):
        """
        噪声扰动法 - 为边界点添加随机噪声
        ======================================
        通过为每个边界点添加基于位置的伪随机噪声，使直线边界产生微小的随机变化。
        使用三角函数组合生成平滑的噪声模式，避免生硬的随机跳跃。
        
        工作原理：
            1. 遍历所有边界点
            2. 根据点的索引位置，使用三角函数生成x、y方向的噪声值
            3. 噪声值通过sin和cos函数组合，产生平滑连续的随机变化
            4. 将噪声值叠加到原始坐标上
            
        参数：
            points (np.ndarray): 边界点数组，形状为 (N, 2)，N为点的数量
                                 每行代表一个点的 [x, y] 坐标
            scale (float, optional): 噪声缩放因子，控制噪声的频率
                                     值越大，噪声变化越快（频率越高）
                                     默认使用 self.noise_scale (0.1)
            octaves (int, optional): 噪声八度数，用于多层次噪声叠加（当前版本未使用）
                                     默认使用 self.noise_octaves (4)
            
        返回：
            np.ndarray: 添加噪声后的点数组，形状与输入相同 (N, 2)
            
        效果特点：
            - 产生平滑的、连续的随机变化
            - 适合创建微小的自然波动
            - 保持河岸的整体形状不变
            - 噪声幅度约为 ±10 像素
            
        使用场景：
            - 为过于规则的边界添加自然感
            - 作为其他算法的预处理步骤
            - 模拟自然河岸的微小起伏
        """
        # 如果未指定参数，使用默认值
        if scale is None:
            scale = self.noise_scale
        if octaves is None:
            octaves = self.noise_octaves
            
        noisy_points = []
        
        # 遍历每个边界点
        for i, (x, y) in enumerate(points):
            # 使用简单的伪随机噪声函数生成x方向的噪声
            # i * scale：根据点的索引生成不同的噪声值
            # * 10：放大噪声幅度到约 ±10 像素
            noise_x = self._simple_noise(i * scale) * 10
            
            # 为y方向生成独立的噪声（通过加1000确保与x方向噪声不同）
            noise_y = self._simple_noise(i * scale + 1000) * 10
            
            # 将噪声添加到原始坐标上
            noisy_points.append([x + noise_x, y + noise_y])
        
        # 将列表转换为NumPy数组并返回
        return np.array(noisy_points)
    
    def _simple_noise(self, x):
        """
        简单的伪随机噪声函数（内部辅助函数）
        ========================================
        使用三角函数的组合生成平滑的伪随机噪声值。
        
        数学原理：
            通过三个不同频率的三角函数（sin和cos）相乘，
            产生复杂但平滑连续的波形。三个频率（0.1, 0.07, 0.13）
            是互质的，确保噪声模式不会过早重复。
            
        参数：
            x (float): 输入值，通常是点的索引乘以缩放因子
            
        返回：
            float: 噪声值，范围约在 [-1, 1] 之间
            
        公式：
            noise = sin(x * 0.1) × cos(x * 0.07) × sin(x * 0.13)
            
        特点：
            - 输出值连续平滑，没有突变
            - 看起来随机但实际上是确定性的（相同输入产生相同输出）
            - 计算快速，无需随机数生成器
            - 适合生成自然的、有机的变化模式
        """
        return np.sin(x * 0.1) * np.cos(x * 0.07) * np.sin(x * 0.13)
    
    def smooth_with_bezier(self, points, smoothness=None):
        """
        贝塞尔曲线平滑法 - 使用B样条曲线平滑边界
        ============================================
        使用scipy的样条插值函数，将离散的边界点拟合成光滑的曲线。
        通过增加插值点的数量，使原本折线状的边界变得圆润流畅。
        
        工作原理：
            1. 使用 splprep 对输入点进行B样条参数化拟合
            2. smoothness 参数控制拟合的松紧程度
            3. 在拟合的曲线上重新采样更多的点
            4. 生成的点数是原始点数的2倍，使曲线更加平滑
            
        参数：
            points (np.ndarray): 边界点数组，形状为 (N, 2)
                                 N >= 3 才能进行样条拟合
            smoothness (float, optional): 平滑度参数，影响拟合的松紧程度
                                          - 0: 精确通过所有点（插值）
                                          - 越大: 拟合越松，曲线越平滑但可能偏离原点
                                          默认使用 self.smoothness (0.3)
            
        返回：
            np.ndarray: 平滑后的点数组，形状为 (N*2, 2)
                        点数是原始点数的2倍
            
        异常处理：
            如果样条插值失败（如点太少或共线），返回原始点数组
            
        数学背景：
            - B样条（B-Spline）是一种分段多项式曲线
            - 具有局部控制性：修改一个点只影响局部曲线
            - 曲线总是在控制点的凸包内，保证稳定性
            
        效果特点：
            - 消除尖锐的转角，产生流畅的曲线
            - 保持整体形状趋势
            - 曲线连续且可微，视觉效果自然
            - 适合处理已经较为规则的边界
            
        使用场景：
            - 消除噪声导致的尖锐转角
            - 将直线边界转换为曲线
            - 作为其他算法的后处理步骤
            - 创建视觉上更加优雅的河岸形态
        """
        # 如果未指定平滑度，使用默认值
        if smoothness is None:
            smoothness = self.smoothness
            
        # 至少需要3个点才能进行样条拟合
        if len(points) < 3:
            return points
            
        try:
            # 使用B样条进行参数化曲线拟合
            # points[:, 0]: 所有点的x坐标
            # points[:, 1]: 所有点的y坐标
            # s=smoothness: 平滑因子，控制拟合松紧度
            # tck: 样条表示（knots, coefficients, degree）
            # u: 参数化的点位置 [0, 1]
            tck, u = splprep([points[:, 0], points[:, 1]], s=smoothness)
            
            # 在[0, 1]区间生成更密集的参数值
            # 生成原始点数的2倍，使曲线更平滑
            u_new = np.linspace(0, 1, len(points) * 2)
            
            # 在新的参数值上评估样条曲线，得到平滑的点
            smooth_points = splev(u_new, tck)
            
            # 将x和y坐标合并成 (N*2, 2) 的数组
            return np.column_stack(smooth_points)
        except:
            # 如果样条插值失败（例如点共线或数值问题），返回原始点
            return points
    
    def fractal_subdivision(self, points, iterations=None, randomness=None):
        """
        分形细分法 - 使用递归中点细分创建自然边界
        ==============================================
        这是一种经典的分形生成算法，通过递归地细分线段并添加随机偏移，
        创建具有自相似性的自然边界。每次迭代将点数翻倍，增加边界的细节层次。
        
        算法原理：
            1. 对于每两个相邻点，计算它们的中点
            2. 为中点添加垂直于线段方向的随机偏移
            3. 将偏移后的中点插入到原始点之间
            4. 重复此过程多次，每次迭代都增加一层细节
            
        分形特性：
            - 自相似性：放大后的局部与整体具有相似的形态
            - 细节层次：多次迭代产生多尺度的细节
            - 不规则性：随机偏移产生自然的不规则形状
            
        参数：
            points (np.ndarray): 边界点数组，形状为 (N, 2)
            iterations (int, optional): 细分迭代次数
                                        - 0次: 不变
                                        - 1次: 点数翻倍到 2N-1
                                        - 2次: 点数增至 4N-3
                                        - 3次: 点数增至 8N-7
                                        默认使用 self.fractal_iterations (3)
            randomness (float, optional): 随机性强度，控制偏移的标准差
                                          值越大，边界越不规则
                                          实际偏移 = randomness * 5 像素
                                          默认使用 self.fractal_randomness (0.5)
            
        返回：
            np.ndarray: 细分后的点数组，形状为 (M, 2)
                        M ≈ N * 2^iterations
            
        数学公式：
            对于相邻点 p1, p2：
            - 中点: mid = (p1 + p2) / 2
            - 偏移: offset ~ N(0, randomness * 5)
            - 新点: mid_new = mid + offset
            
        效果特点：
            - 产生自然的、分形的海岸线效果
            - 细节丰富，具有多尺度变化
            - 保持整体形状的同时增加局部复杂度
            - 每次运行结果不同（因为随机偏移）
            
        使用场景：
            - 创建逼真的自然河岸
            - 模拟海岸线、山脉轮廓等自然地形
            - 为过于平滑的边界添加细节
            - 生成具有分形特征的艺术效果
            
        计算复杂度：
            时间复杂度: O(N * 2^iterations)
            空间复杂度: O(N * 2^iterations)
        """
        # 如果未指定参数，使用默认值
        if iterations is None:
            iterations = self.fractal_iterations
        if randomness is None:
            randomness = self.fractal_randomness
            
        # 复制点数组并转换为浮点数（用于精确计算）
        current_points = points.copy().astype(float)
        
        # 执行指定次数的细分迭代
        for _ in range(iterations):
            new_points = []  # 存储本次迭代生成的新点列表
            
            # 遍历所有相邻点对
            for i in range(len(current_points) - 1):
                p1 = current_points[i]      # 当前点
                p2 = current_points[i + 1]  # 下一个点
                
                # 计算两点的中点坐标
                mid_x = (p1[0] + p2[0]) / 2
                mid_y = (p1[1] + p2[1]) / 2
                
                # 生成随机偏移量（使用高斯分布）
                # 均值为0，标准差为 randomness * 5
                # 高斯分布产生更自然的偏移（大多数偏移较小，少数较大）
                offset_x = np.random.normal(0, randomness * 5)
                offset_y = np.random.normal(0, randomness * 5)
                
                # 先添加原始点p1
                new_points.append(p1)
                # 再添加带随机偏移的中点
                new_points.append([mid_x + offset_x, mid_y + offset_y])
            
            # 添加最后一个点（它没有"下一个点"，所以在循环外处理）
            new_points.append(current_points[-1])
            
            # 将新点列表转换为NumPy数组，作为下一次迭代的输入
            current_points = np.array(new_points)
        
        return current_points
    
    def simulate_erosion(self, points, iterations=None, erosion_strength=None):
        """
        侵蚀模拟法 - 模拟自然河流的侵蚀过程
        ======================================
        模拟河水对河岸的侵蚀作用，通过在垂直于河流方向上添加随机偏移，
        模拟水流冲刷导致的河岸变化。这种方法可以产生非常自然的河岸形态。
        
        物理原理：
            真实河流中，水流会侵蚀河岸，导致河岸在垂直于水流方向上发生变化。
            凹岸（河流外侧）侵蚀较强，凸岸（河流内侧）沉积较多。
            本算法简化了这一过程，通过随机偏移模拟侵蚀的不确定性。
            
        算法流程：
            1. 对于每个内部点（非端点），计算其前后两点确定的局部河流方向
            2. 计算垂直于河流方向的向量（侵蚀方向）
            3. 在侵蚀方向上添加随机偏移（模拟侵蚀的随机性）
            4. 重复多次迭代，模拟长期的侵蚀过程
            
        参数：
            points (np.ndarray): 边界点数组，形状为 (N, 2)
            iterations (int, optional): 侵蚀迭代次数，模拟侵蚀时间的长度
                                        - 次数越多，侵蚀效果越明显
                                        - 但过多会导致形状过度扭曲
                                        默认使用 self.erosion_iterations (50)
            erosion_strength (float, optional): 侵蚀强度，控制每次偏移的幅度
                                                 值越大，侵蚀效果越强
                                                 实际偏移服从高斯分布 N(0, erosion_strength)
                                                 默认使用 self.erosion_strength (0.1)
            
        返回：
            np.ndarray: 侵蚀后的点数组，形状保持 (N, 2)
            
        数学公式：
            对于点 i：
            - 河流方向: river_dir = point[i+1] - point[i-1]
            - 垂直方向: perpendicular = [-river_dir.y, river_dir.x] (逆时针旋转90°)
            - 单位化: perpendicular = perpendicular / ||perpendicular||
            - 侵蚀偏移: offset = perpendicular × N(0, erosion_strength)
            - 新位置: point[i] = point[i] + offset
            
        技术细节：
            - 只处理内部点，保持端点不变（避免边界移动）
            - 使用向量叉乘的2D版本计算垂直方向
            - 检查河流方向向量非零，避免除零错误
            - 多次小幅度迭代比一次大幅度偏移效果更自然
            
        效果特点：
            - 产生非常自然的、不规则的河岸形态
            - 模拟真实的侵蚀物理过程
            - 局部变化依赖于河流方向，更符合自然规律
            - 随机性使每次结果略有不同
            
        使用场景：
            - 创建逼真的自然河岸
            - 模拟河流的长期演化
            - 为规则边界添加自然的不规则性
            - 与其他方法组合使用，增强真实感
            
        注意事项：
            - 迭代次数过多可能导致河岸过度扭曲或自相交
            - 强度过大可能使河岸形状失控
            - 建议使用较小的强度和较多的迭代次数
        """
        # 如果未指定参数，使用默认值
        if iterations is None:
            iterations = self.erosion_iterations
        if erosion_strength is None:
            erosion_strength = self.erosion_strength
            
        # 复制点数组并转换为浮点数（用于精确计算）
        current_points = points.copy().astype(float)
        
        # 执行指定次数的侵蚀迭代
        for _ in range(iterations):
            # 只处理内部点（i = 1 到 N-2），保持端点不变
            for i in range(1, len(current_points) - 1):
                # 获取当前点及其前后相邻点
                prev_point = current_points[i-1]  # 前一个点
                curr_point = current_points[i]    # 当前点
                next_point = current_points[i+1]  # 后一个点
                
                # 计算局部河流方向向量（从前一点指向后一点）
                # 这给出了当前点处河流的整体流向
                river_dir = next_point - prev_point
                
                # 检查河流方向向量是否非零（避免除零错误）
                if np.linalg.norm(river_dir) > 0:
                    # 计算垂直于河流方向的向量（侵蚀方向）
                    # 2D向量的垂直向量：(x, y) -> (-y, x) （逆时针旋转90度）
                    perpendicular = np.array([-river_dir[1], river_dir[0]])
                    
                    # 将垂直向量归一化为单位向量
                    perpendicular = perpendicular / np.linalg.norm(perpendicular)
                    
                    # 在垂直方向上生成随机偏移量
                    # 使用高斯分布，均值为0，标准差为 erosion_strength
                    # 乘以单位向量得到具有方向的偏移向量
                    erosion_offset = perpendicular * np.random.normal(0, erosion_strength)
                    
                    # 将侵蚀偏移应用到当前点
                    current_points[i] += erosion_offset
        
        return current_points
    
    def create_natural_river_bank(self, boundary_points, method='mixed'):
        """
        创建自然河岸的综合方法（核心接口函数）
        ==========================================
        这是河岸自然化的主要入口函数，根据指定的方法选择合适的算法
        对河岸边界进行自然化处理。支持五种处理方法和一种混合方法。
        
        设计理念：
            不同的方法适合不同的场景：
            - noise: 快速添加微小变化，适合已经较为自然的边界
            - smooth: 消除尖锐转角，适合需要柔和曲线的场景
            - fractal: 创建丰富细节，适合需要复杂形态的场景
            - erosion: 模拟物理过程，适合追求真实感的场景
            - mixed: 综合所有优点，产生最佳的自然效果（推荐）
            
        参数：
            boundary_points (np.ndarray): 原始边界点数组，形状为 (N, 2)
                                          表示河岸边界的一系列离散点
            method (str): 处理方法，可选值：
                         - 'noise': 仅使用噪声扰动法
                         - 'smooth': 仅使用贝塞尔平滑法
                         - 'fractal': 仅使用分形细分法
                         - 'erosion': 仅使用侵蚀模拟法
                         - 'mixed': 混合方法（默认，推荐）
                         - 其他: 返回原始边界不作处理
            
        返回：
            np.ndarray: 自然化后的边界点数组
                        点的数量可能与输入不同（取决于使用的方法）
            
        各方法特点对比：
            方法      |  速度  |  细节  |  平滑度  |  真实感  |  点数变化
            ---------|--------|--------|----------|----------|----------
            noise    |  最快  |  低    |  低      |  低      |  不变
            smooth   |  快    |  低    |  最高    |  中      |  翻倍
            fractal  |  中    |  最高  |  中      |  高      |  指数增长
            erosion  |  慢    |  高    |  中      |  最高    |  不变
            mixed    |  最慢  |  很高  |  高      |  很高    |  显著增加
            
        混合方法的处理流程（method='mixed'）：
            1. 噪声扰动（scale=0.05, octaves=3）
               └─ 目的：为直线边界添加初始的微小变化
               └─ 效果：产生轻微的波动，打破完全的直线
               
            2. 贝塞尔平滑（smoothness=0.2）
               └─ 目的：将噪声产生的尖锐变化平滑化
               └─ 效果：产生流畅的曲线，消除生硬感
               └─ 点数：翻倍（提高分辨率）
               
            3. 分形细分（iterations=2, randomness=0.3）
               └─ 目的：在平滑的基础上添加多尺度细节
               └─ 效果：产生自相似的自然纹理
               └─ 点数：再次翻倍（进一步提高分辨率）
               
            4. 侵蚀模拟（iterations=20, erosion_strength=0.05）
               └─ 目的：模拟物理侵蚀，增加真实感
               └─ 效果：在垂直于河流方向产生自然变化
               └─ 点数：不变（仅调整位置）
               
        性能考虑：
            - 单一方法处理速度快，适合实时预览
            - 混合方法处理质量高，适合最终输出
            - 点数较多时，混合方法可能较慢（但通常可接受）
            
        使用建议：
            - 快速预览：使用 'noise' 或 'smooth'
            - 最终输出：使用 'mixed'（默认）
            - 特定需求：根据上表选择合适的单一方法
            - 点数过多：考虑先降采样再处理
        """
        # 边界条件：少于2个点无法处理，直接返回
        if len(boundary_points) < 2:
            return boundary_points
            
        # 根据指定方法选择处理算法
        if method == 'noise':
            # 仅噪声扰动：快速添加微小变化
            return self.add_noise_perturbation(boundary_points)
            
        elif method == 'smooth':
            # 仅贝塞尔平滑：产生流畅曲线
            return self.smooth_with_bezier(boundary_points)
            
        elif method == 'fractal':
            # 仅分形细分：创建丰富细节
            return self.fractal_subdivision(boundary_points)
            
        elif method == 'erosion':
            # 仅侵蚀模拟：模拟物理过程
            return self.simulate_erosion(boundary_points)
            
        elif method == 'mixed':
            # 混合方法：四步流水线处理，产生最佳效果
            
            # 步骤1：添加轻微的初始噪声扰动
            # 使用较小的scale（0.05）和较少的octaves（3），避免过度扰动
            noisy_points = self.add_noise_perturbation(
                boundary_points, 
                scale=0.05,   # 较小的频率，产生平缓的波动
                octaves=3     # 3层噪声，适中的复杂度
            )
            
            # 步骤2：使用贝塞尔曲线平滑处理
            # 较小的smoothness（0.2）确保曲线紧密贴合点，同时足够平滑
            smooth_points = self.smooth_with_bezier(
                noisy_points, 
                smoothness=0.2  # 较紧的拟合，保留形状特征
            )
            
            # 步骤3：应用分形细分添加多尺度细节
            # 2次迭代产生适量细节，randomness=0.3提供中等随机性
            detailed_points = self.fractal_subdivision(
                smooth_points, 
                iterations=2,      # 2次细分，点数增加4倍
                randomness=0.3     # 中等随机性，自然但不过分
            )
            
            # 步骤4：轻微侵蚀模拟增加真实感
            # 较少的迭代（20）和较小的强度（0.05），避免过度扭曲
            natural_points = self.simulate_erosion(
                detailed_points, 
                iterations=20,           # 适度的侵蚀迭代
                erosion_strength=0.05    # 微小的侵蚀强度
            )
            
            return natural_points
            
        else:
            # 未知方法：返回原始边界不作处理
            return boundary_points
    
    def process_river_banks(self, upper_points, lower_points, method='mixed'):
        """
        处理上下两条河岸（批量处理接口）
        ======================================
        同时处理河流的上下两条河岸边界，使用相同的方法和参数，
        确保两条河岸具有一致的风格和自然度。
        
        应用场景：
            河流通常有两条平行的河岸（上岸和下岸），需要同时处理
            才能获得协调一致的视觉效果。本函数简化了批量处理的流程。
            
        参数：
            upper_points (np.ndarray): 上河岸边界点数组，形状为 (N1, 2)
                                       表示河流上侧的河岸边界
            lower_points (np.ndarray): 下河岸边界点数组，形状为 (N2, 2)
                                       表示河流下侧的河岸边界
                                       注意：N1和N2可以不同
            method (str): 处理方法，传递给 create_natural_river_bank()
                         可选：'noise', 'smooth', 'fractal', 'erosion', 'mixed'
                         默认：'mixed'（推荐）
            
        返回：
            tuple: (processed_upper, processed_lower)
                   - processed_upper: 处理后的上河岸点数组
                   - processed_lower: 处理后的下河岸点数组
            
        处理逻辑：
            1. 独立处理每条河岸（它们可能有不同的点数）
            2. 使用相同的方法和参数（确保风格一致）
            3. 如果某条河岸点数少于2，保持不变
            4. 返回处理后的两条河岸
            
        注意事项：
            - 两条河岸的处理是独立的（互不影响）
            - 随机算法可能导致两条河岸的随机模式不同
            - 如果需要更精确的对称性，考虑使用确定性方法（如'smooth'）
            
        使用示例：
            ```python
            # 创建处理器
            processor = RiverBankProcessor()
            
            # 处理河岸
            upper_natural, lower_natural = processor.process_river_banks(
                upper_points, 
                lower_points, 
                method='mixed'
            )
            
            # 绘制结果
            plt.plot(upper_natural[:, 0], upper_natural[:, 1], 'b-')
            plt.plot(lower_natural[:, 0], lower_natural[:, 1], 'r-')
            ```
        """
        # 初始化为原始点（如果处理失败或点数不足，返回原始值）
        processed_upper = upper_points
        processed_lower = lower_points
        
        # 处理上河岸（至少需要2个点）
        if len(upper_points) >= 2:
            processed_upper = self.create_natural_river_bank(upper_points, method)
        
        # 处理下河岸（至少需要2个点）
        if len(lower_points) >= 2:
            processed_lower = self.create_natural_river_bank(lower_points, method)
        
        # 返回处理后的两条河岸
        return processed_upper, processed_lower

# ============================================================================
# 便捷函数（模块级别的快捷接口）
# ============================================================================

def create_river_bank_processor(**kwargs):
    """
    创建河岸处理器实例（工厂函数）
    ==================================
    这是一个便捷的工厂函数，用于快速创建并配置 RiverBankProcessor 实例。
    可以在创建时直接设置自定义参数，无需先创建再配置。
    
    参数：
        **kwargs: 任意关键字参数，用于设置处理器的属性
                  支持的参数包括：
                  - noise_scale: 噪声缩放因子
                  - noise_octaves: 噪声八度数
                  - smoothness: 平滑度
                  - fractal_iterations: 分形迭代次数
                  - fractal_randomness: 分形随机性
                  - erosion_iterations: 侵蚀迭代次数
                  - erosion_strength: 侵蚀强度
    
    返回：
        RiverBankProcessor: 配置好的处理器实例
    
    使用示例：
        ```python
        # 创建使用默认参数的处理器
        processor = create_river_bank_processor()
        
        # 创建自定义参数的处理器
        processor = create_river_bank_processor(
            smoothness=0.5,
            fractal_iterations=4,
            erosion_strength=0.2
        )
        ```
    
    优势：
        - 一行代码完成创建和配置
        - 代码更简洁、可读性更好
        - 适合函数式编程风格
    """
    processor = RiverBankProcessor()
    processor.set_parameters(**kwargs)
    return processor

def naturalize_river_banks(upper_points, lower_points, method='mixed', **kwargs):
    """
    自然化河岸的一站式便捷函数
    ============================
    这是最高级别的便捷函数，封装了创建处理器、配置参数、处理河岸的
    全部流程。适合简单场景下的快速使用，无需管理处理器对象。
    
    功能说明：
        1. 自动创建 RiverBankProcessor 实例
        2. 根据提供的参数配置处理器
        3. 处理上下两条河岸
        4. 返回处理结果
        5. 处理器在函数结束后自动释放
    
    参数：
        upper_points (np.ndarray): 上河岸边界点数组，形状为 (N1, 2)
        lower_points (np.ndarray): 下河岸边界点数组，形状为 (N2, 2)
        method (str): 处理方法，默认 'mixed'
                     可选：'noise', 'smooth', 'fractal', 'erosion', 'mixed'
        **kwargs: 处理器配置参数（同 create_river_bank_processor）
    
    返回：
        tuple: (processed_upper, processed_lower)
               处理后的上下河岸点数组
    
    使用示例：
        ```python
        # 最简单的使用方式（使用所有默认值）
        upper_natural, lower_natural = naturalize_river_banks(
            upper_points, 
            lower_points
        )
        
        # 指定处理方法
        upper_natural, lower_natural = naturalize_river_banks(
            upper_points, 
            lower_points, 
            method='smooth'
        )
        
        # 指定方法和自定义参数
        upper_natural, lower_natural = naturalize_river_banks(
            upper_points, 
            lower_points, 
            method='mixed',
            smoothness=0.5,
            fractal_iterations=4
        )
        ```
    
    适用场景：
        - 脚本式的一次性处理
        - 不需要重复使用同一处理器的情况
        - 快速原型开发和测试
        - 简化的API接口
    
    注意事项：
        - 每次调用都会创建新的处理器实例
        - 如果需要多次处理，考虑重用 RiverBankProcessor 实例
        - 对于批量处理，创建一个处理器实例会更高效
    """
    # 创建并配置处理器
    processor = create_river_bank_processor(**kwargs)
    # 处理河岸并返回结果
    return processor.process_river_banks(upper_points, lower_points, method)
