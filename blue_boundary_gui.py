import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
from river_bank_processor import RiverBankProcessor, naturalize_river_banks

# 全局变量存储图片数据
original_image = None
processed_image = None

# 全局变量存储界面组件
root = None
image_label = None
result_label = None
info_label = None
process_btn = None
save_btn = None
h_min = None
h_max = None
min_area = None
naturalize_var = None
method_var = None
bank_processor = None

def create_main_window():
    """创建主窗口"""
    global root, bank_processor
    root = tk.Tk()
    root.title("地形生成器")
    root.geometry("1200x600")
    root.configure(bg='#f0f0f0')
    
    # 初始化河岸处理器
    bank_processor = RiverBankProcessor()
    
    # 创建主框架
    main_frame = tk.Frame(root, bg='#f0f0f0')
    main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    # 创建左右两个面板
    create_left_panel(main_frame)
    create_right_panel(main_frame)

def create_left_panel(parent):
    """创建左侧面板（输入）"""
    global image_label, info_label, process_btn
    
    left_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=2)
    left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
    
    # 标题
    title_label = tk.Label(left_frame, text="原始图片", font=('微软雅黑', 16, 'bold'), bg='white')
    title_label.pack(pady=10)
    
    # 上传按钮
    upload_btn = tk.Button(
        left_frame, 
        text="选择图片", 
        command=upload_image,
        font=('微软雅黑', 12),
        bg='#4CAF50',
        fg='white',
        padx=20,
        pady=10
    )
    upload_btn.pack(pady=10)
    
    # 图片显示区域
    image_frame = tk.Frame(left_frame, bg='white')
    image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    # 图片标签
    image_label = tk.Label(image_frame, text="请选择一张图片", bg='white', fg='gray')
    image_label.pack(expand=True)
    
    # 图片信息
    info_label = tk.Label(left_frame, text="", bg='white', fg='gray', font=('Arial', 10))
    info_label.pack(pady=5)

def create_right_panel(parent):
    """创建右侧面板（输出）"""
    global result_label, process_btn, save_btn, h_min, h_max, min_area, naturalize_var, method_var
    
    right_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=2)
    right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
    
    # 标题
    title_label = tk.Label(right_frame, text="处理结果", font=('微软雅黑', 16, 'bold'), bg='white')
    title_label.pack(pady=10)
    
    # 处理按钮
    process_btn = tk.Button(
        right_frame, 
        text="提取蓝色边界", 
        command=process_image,
        font=('微软雅黑', 12),
        bg='#2196F3',
        fg='white',
        padx=20,
        pady=10,
        state=tk.DISABLED
    )
    process_btn.pack(pady=10)
    
    # 参数设置框架
    params_frame = tk.LabelFrame(right_frame, text="参数设置", bg='white', font=('微软雅黑', 10))
    params_frame.pack(fill=tk.X, padx=10, pady=5)
    
    # HSV范围设置
    tk.Label(params_frame, text="蓝色HSV范围:", bg='white', font=('微软雅黑', 9)).pack(anchor=tk.W, padx=5)
    
    h_frame = tk.Frame(params_frame, bg='white')
    h_frame.pack(fill=tk.X, padx=5, pady=2)
    tk.Label(h_frame, text="H:", bg='white', font=('微软雅黑', 9)).pack(side=tk.LEFT)
    h_min = tk.Scale(h_frame, from_=0, to=180, orient=tk.HORIZONTAL, bg='white')
    h_min.set(100)
    h_min.pack(side=tk.LEFT, fill=tk.X, expand=True)
    tk.Label(h_frame, text="到", bg='white', font=('微软雅黑', 9)).pack(side=tk.LEFT)
    h_max = tk.Scale(h_frame, from_=0, to=180, orient=tk.HORIZONTAL, bg='white')
    h_max.set(130)
    h_max.pack(side=tk.LEFT, fill=tk.X, expand=True)
    
    # 最小面积设置
    area_frame = tk.Frame(params_frame, bg='white')
    area_frame.pack(fill=tk.X, padx=5, pady=2)
    tk.Label(area_frame, text="最小面积:", bg='white', font=('微软雅黑', 9)).pack(side=tk.LEFT)
    min_area = tk.Scale(area_frame, from_=10, to=1000, orient=tk.HORIZONTAL, bg='white')
    min_area.set(100)
    min_area.pack(side=tk.LEFT, fill=tk.X, expand=True)
    
    # 河岸自然化设置
    naturalize_frame = tk.LabelFrame(right_frame, text="河岸自然化", bg='white', font=('微软雅黑', 10))
    naturalize_frame.pack(fill=tk.X, padx=10, pady=5)
    
    # 自然化开关
    naturalize_var = tk.BooleanVar(value=True)
    naturalize_check = tk.Checkbutton(
        naturalize_frame, 
        text="启用河岸自然化", 
        variable=naturalize_var,
        bg='white',
        font=('微软雅黑', 9)
    )
    naturalize_check.pack(anchor=tk.W, padx=5, pady=2)
    
    # 处理方法选择
    method_frame = tk.Frame(naturalize_frame, bg='white')
    method_frame.pack(fill=tk.X, padx=5, pady=2)
    tk.Label(method_frame, text="处理方法:", bg='white', font=('微软雅黑', 9)).pack(side=tk.LEFT)
    
    method_var = tk.StringVar(value="mixed")
    method_combo = ttk.Combobox(
        method_frame, 
        textvariable=method_var,
        values=["noise", "smooth", "fractal", "erosion", "mixed"],
        state="readonly",
        width=10
    )
    method_combo.pack(side=tk.LEFT, padx=5)
    
    # 添加方法说明
    method_labels = {
        "noise": "噪声扰动",
        "smooth": "贝塞尔平滑", 
        "fractal": "分形细分",
        "erosion": "侵蚀模拟",
        "mixed": "混合方法"
    }
    
    def update_method_label(event=None):
        method = method_var.get()
        if method in method_labels:
            method_label.config(text=f"当前方法: {method_labels[method]}")
    
    method_combo.bind("<<ComboboxSelected>>", update_method_label)
    
    method_label = tk.Label(method_frame, text="当前方法: 混合方法", bg='white', font=('微软雅黑', 8), fg='gray')
    method_label.pack(side=tk.LEFT, padx=5)
    
    # 结果图片显示区域
    result_frame = tk.Frame(right_frame, bg='white')
    result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    # 结果图片标签
    result_label = tk.Label(result_frame, text="处理结果将显示在这里", bg='white', fg='gray')
    result_label.pack(expand=True)
    
    # 保存按钮
    save_btn = tk.Button(
        right_frame, 
        text="保存结果", 
        command=save_result,
        font=('微软雅黑', 12),
        bg='#FF9800',
        fg='white',
        padx=20,
        pady=10,
        state=tk.DISABLED
    )
    save_btn.pack(pady=10)

def upload_image():
    """上传图片"""
    global original_image, image_label, info_label, process_btn
    
    file_path = filedialog.askopenfilename(
        title="选择图片",
        filetypes=[
            ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif"),
            ("所有文件", "*.*")
        ]
    )
    
    if file_path:
        try:
            # 读取图片
            original_image = cv2.imread(file_path)
            if original_image is None:
                messagebox.showerror("错误", "无法读取图片文件")
                return
            
            # 显示图片
            display_image(original_image, image_label)
            
            # 更新信息
            height, width = original_image.shape[:2]
            info_label.config(text=f"尺寸: {width}x{height} 像素")
            
            # 启用处理按钮
            process_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            messagebox.showerror("错误", f"读取图片时出错: {str(e)}")

def display_image(image, label_widget, max_size=(400, 400)):
    """在标签中显示图片"""
    # 调整图片大小以适应显示区域
    height, width = image.shape[:2]
    ratio = min(max_size[0]/width, max_size[1]/height)
    new_width = int(width * ratio)
    new_height = int(height * ratio)
    
    # 调整图片大小
    resized_image = cv2.resize(image, (new_width, new_height))
    
    # 转换颜色空间（BGR -> RGB）
    rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
    
    # 转换为PIL图片
    pil_image = Image.fromarray(rgb_image)
    photo = ImageTk.PhotoImage(pil_image)
    
    # 更新标签
    label_widget.config(image=photo, text="")
    label_widget.image = photo  # 保持引用

def process_image():
    """处理图片，提取蓝色边界"""
    global original_image, processed_image, result_label, save_btn, h_min, h_max, min_area, naturalize_var, method_var, bank_processor
    
    if original_image is None:
        messagebox.showwarning("警告", "请先选择一张图片")
        return
    
    try:
        # 获取参数
        h_min_val = h_min.get()
        h_max_val = h_max.get()
        min_area_val = min_area.get()
        naturalize_enabled = naturalize_var.get()
        method = method_var.get()
        
        # 处理图片
        processed_image = extract_blue_boundaries_with_naturalization(
            original_image, h_min_val, h_max_val, min_area_val, naturalize_enabled, method
        )
        
        # 显示结果
        display_image(processed_image, result_label)
        
        # 启用保存按钮
        save_btn.config(state=tk.NORMAL)
        
        messagebox.showinfo("成功", "蓝色边界提取完成！")
        
    except Exception as e:
        messagebox.showerror("错误", f"处理图片时出错: {str(e)}")

def extract_blue_boundaries_with_naturalization(image, h_min_val, h_max_val, min_area_val, naturalize_enabled=True, method='mixed'):
    """提取蓝色区域边界并可选地进行河岸自然化"""
    # 转换到HSV颜色空间
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 定义蓝色的HSV范围
    lower_blue = np.array([h_min_val, 50, 50])
    upper_blue = np.array([h_max_val, 255, 255])
    
    # 创建蓝色区域的掩码
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # 形态学操作，去除噪声
    kernel = np.ones((5,5), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    
    # 查找轮廓
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 创建输出图像（黑色背景）
    output_image = np.zeros_like(image)
    
    # 为每个蓝色区域绘制边界
    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)
        if area < min_area_val:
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
                upper_points, lower_points = bank_processor.process_river_banks(
                    np.array(upper_points), np.array(lower_points), method
                )
            
            # 绘制上边界线
            if len(upper_points) >= 2:
                upper_points = np.array(upper_points)
                upper_points = upper_points[upper_points[:, 0].argsort()]
                for i in range(len(upper_points) - 1):
                    cv2.line(output_image, tuple(upper_points[i]), tuple(upper_points[i+1]), (255, 0, 0), 3)
            
            # 绘制下边界线
            if len(lower_points) >= 2:
                lower_points = np.array(lower_points)
                lower_points = lower_points[lower_points[:, 0].argsort()]
                for i in range(len(lower_points) - 1):
                    cv2.line(output_image, tuple(lower_points[i]), tuple(lower_points[i+1]), (0, 0, 255), 3)
    
    return output_image

def extract_blue_boundaries(image, h_min_val, h_max_val, min_area_val):
    """提取蓝色区域边界"""
    # 转换到HSV颜色空间
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 定义蓝色的HSV范围
    lower_blue = np.array([h_min_val, 50, 50])
    upper_blue = np.array([h_max_val, 255, 255])
    
    # 创建蓝色区域的掩码
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # 形态学操作，去除噪声
    kernel = np.ones((5,5), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    
    # 查找轮廓
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 创建输出图像（黑色背景）
    output_image = np.zeros_like(image)
    
    # 为每个蓝色区域绘制边界
    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)
        if area < min_area_val:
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
            
            # 绘制上边界线
            if len(upper_points) >= 2:
                upper_points = np.array(upper_points)
                upper_points = upper_points[upper_points[:, 0].argsort()]
                for i in range(len(upper_points) - 1):
                    cv2.line(output_image, tuple(upper_points[i]), tuple(upper_points[i+1]), (255, 0, 0), 3)
            
            # 绘制下边界线
            if len(lower_points) >= 2:
                lower_points = np.array(lower_points)
                lower_points = lower_points[lower_points[:, 0].argsort()]
                for i in range(len(lower_points) - 1):
                    cv2.line(output_image, tuple(lower_points[i]), tuple(lower_points[i+1]), (0, 0, 255), 3)
    
    return output_image

def save_result():
    """保存处理结果"""
    global processed_image
    
    if processed_image is None:
        messagebox.showwarning("警告", "没有可保存的结果")
        return
    
    file_path = filedialog.asksaveasfilename(
        title="保存结果",
        defaultextension=".jpg",
        filetypes=[
            ("JPEG文件", "*.jpg"),
            ("PNG文件", "*.png"),
            ("BMP文件", "*.bmp"),
            ("所有文件", "*.*")
        ]
    )
    
    if file_path:
        try:
            cv2.imwrite(file_path, processed_image)
            messagebox.showinfo("成功", f"结果已保存到: {file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"保存文件时出错: {str(e)}")

def main():
    """主函数"""
    create_main_window()
    root.mainloop()

if __name__ == "__main__":
    main()
