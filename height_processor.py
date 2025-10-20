"""
地形高度处理模块
提供多种方法处理地形高度
"""

import numpy as np
import cv2
from scipy.interpolate import splprep, splev
import random
from picture_processor import PictureProcessor

class HeightProcessor:
    """地形高度处理器类"""
    