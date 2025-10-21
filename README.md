# 蓝色区域边界提取器

这个Python程序可以提取图片中蓝色区域的边界，并将其转换为两条边界线输出。提供命令行版本和图形界面版本。

## 功能特点

- 自动检测图片中的蓝色区域
- 提取蓝色区域的轮廓
- 将轮廓转换为上下两条边界线
- 保持原图尺寸和比例不变
- 支持多种图片格式
- 提供直观的图形界面操作

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 图形界面版本（推荐）

```bash
python blue_boundary_gui.py
```

图形界面功能：
- 左侧：上传和预览原始图片
- 右侧：显示处理结果和参数设置
- 实时调整HSV颜色范围和最小面积参数
- 一键保存处理结果

### 命令行版本

```bash
python blue_boundary_extractor.py input_image.jpg
```

或者指定输出文件：

```bash
python blue_boundary_extractor.py input_image.jpg -o output_image.jpg
```

### 在代码中使用

```python
from blue_boundary_extractor import extract_blue_boundaries

# 提取蓝色区域边界
result = extract_blue_boundaries('input.jpg', 'output.jpg')
```

## 输出说明

- 绿色线条：完整的蓝色区域轮廓
- 蓝色线条：上边界线
- 红色线条：下边界线

## 参数调整

### 图形界面中调整
- H值范围：调整蓝色检测的色相范围
- 最小面积：过滤掉面积过小的区域

### 代码中调整
- `lower_blue` 和 `upper_blue`：调整HSV颜色范围
- `area < 100`：调整最小区域面积阈值
- `epsilon = 0.02`：调整轮廓简化程度

## 注意事项

- 程序会自动过滤掉面积小于设定值的蓝色区域
- 输出图片保持与输入图片相同的尺寸和比例
- 支持常见的图片格式（jpg, png, bmp等）
- 图形界面版本提供更好的用户体验和实时预览

"done"