import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
from river_bank_processor import RiverBankProcessor, naturalize_river_banks

# 全局变量存储图片数据
original_image = None      # 存储用户上传的原始图片（OpenCV格式）
processed_image = None     # 存储处理后的图片结果（OpenCV格式）

# 全局变量存储界面组件
root = None                # 主窗口对象，整个GUI的根容器
image_label = None         # 左侧面板中显示原始图片的标签组件
image_canvas = None        # 左侧面板的画布对象（支持绘制）
result_label = None        # 右侧面板中显示处理结果的标签组件
result_canvas = None       # 右侧面板的画布对象（显示结果）
info_label = None          # 显示图片信息（如尺寸）的标签组件
process_btn = None         # "开始生成"按钮组件
save_btn = None            # "保存结果"按钮组件
save_base_btn = None       # "保存底图"按钮组件
draw_btn = None            # "绘制河流"按钮组件
naturalize_var = None      # 河岸自然化开关的布尔变量（True/False）
method_var = None          # 河岸处理方法选择的下拉框变量（noise/smooth/fractal/erosion/mixed）
bank_processor = None      # 河岸处理器实例对象，用于执行河岸自然化算法

# 绘图相关全局变量
drawing_window = None       # 绘图窗口对象
drawing_canvas = None      # 绘图画布对象
drawing_image = None       # 绘图图像数据
is_drawing = False         # 是否正在绘制
last_x = 0                 # 上次绘制的x坐标
last_y = 0                 # 上次绘制的y坐标
current_brush_size = 50   # 当前画笔大小
is_drawing_mode = False    # 是否处于绘制模式

def create_main_window():
    """创建主窗口"""
    global root, bank_processor
    root = tk.Tk()    #创建一个主对象窗口
    root.title("地形生成器")    #设置窗口标题
    root.geometry("1200x600")    #设置窗口大小
    root.configure(bg='#f0f0f0')    #设置窗口背景颜色
    
    # 初始化河岸处理器
    bank_processor = RiverBankProcessor()    #初始化河岸处理器
    
    # 创建可拖动的分隔面板（PanedWindow）
    paned_window = tk.PanedWindow(
        root, 
        orient=tk.HORIZONTAL,  # 横向分隔
        bg='#f0f0f0',
        sashwidth=8,           # 分隔条宽度
        sashrelief=tk.RAISED,  # 分隔条样式
        showhandle=True        # 显示拖动手柄
    )
    paned_window.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    # 创建左右两个面板
    create_left_panel(paned_window)    #创建左侧面板
    create_right_panel(paned_window)   #创建右侧面板

def create_left_panel(parent):
    """创建左侧面板（输入）"""
    global image_label, image_canvas, info_label, process_btn, draw_btn, save_base_btn
    # image_label: 用于显示用户上传的原始图片
    # image_canvas: 支持绘制的画布对象
    # info_label: 用于显示图片的基本信息（如尺寸）
    # process_btn: 处理按钮，在图片上传后启用
    # draw_btn: 绘制河流按钮
    # save_base_btn: 保存底图按钮
    
    left_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=2)    #创建一个左侧面板      
    parent.add(left_frame, minsize=300)    #将左侧面板添加到PanedWindow，最小宽度300像素
    
    # 顶部标题和按钮区域
    top_frame = tk.Frame(left_frame, bg='white')
    top_frame.pack(fill=tk.X, padx=10, pady=10)
    
    # 标题
    title_label = tk.Label(top_frame, text="原始图片", font=('微软雅黑', 16, 'bold'), bg='white')
    title_label.pack(side=tk.LEFT)
    
    # 按钮区域
    button_frame = tk.Frame(top_frame, bg='white')
    button_frame.pack(side=tk.RIGHT)
    
    # 画笔大小调节
    brush_frame = tk.Frame(button_frame, bg='white')
    brush_frame.pack(side=tk.LEFT, padx=(0, 10))
    
    tk.Label(brush_frame, text="画笔:", font=('微软雅黑', 10), bg='white').pack(side=tk.LEFT)
    brush_size = tk.Scale(
        brush_frame, 
        from_=25, 
        to=200, 
        orient=tk.HORIZONTAL, 
        bg='white',
        length=100,
        command=update_brush_size
    )
    brush_size.set(50)  # 默认画笔大小
    brush_size.pack(side=tk.LEFT, padx=5)
    
    # 开始绘制按钮
    draw_btn = tk.Button(
        button_frame, 
        text="开始绘制", 
        command=start_drawing_mode,
        font=('微软雅黑', 12),
        bg='#FF6B35',
        fg='white',
        padx=15,
        pady=5
    )
    draw_btn.pack(side=tk.LEFT, padx=(0, 5))
    
    # 清空画布按钮
    clear_btn = tk.Button(
        button_frame, 
        text="清空画布", 
        command=clear_canvas,
        font=('微软雅黑', 12),
        bg='#FF4444',
        fg='white',
        padx=15,
        pady=5
    )
    clear_btn.pack(side=tk.LEFT, padx=(0, 5))
    
    # 上传按钮
    upload_btn = tk.Button(
        button_frame, 
        text="导入图片", 
        command=upload_image,
        font=('微软雅黑', 12),
        bg='#4CAF50',
        fg='white',
        padx=20,
        pady=5
    )
    upload_btn.pack(side=tk.LEFT)
    
    # 图片显示区域与画布区域一致 (16:9比例，横向可拉伸)
    image_canvas = tk.Canvas(
        left_frame, 
        bg='#F5F5F5', 
        cursor='crosshair',
        highlightthickness=0,
        relief='solid',
        bd=1
    )
    image_canvas.pack(fill=tk.X, padx=10, pady=(0, 10))
    
    # 绑定窗口大小改变事件，保持16:9比例
    def maintain_aspect_ratio(event=None):
        # 获取当前宽度
        width = image_canvas.winfo_width()
        # 计算16:9比例的高度
        height = int(width * 9 / 16)
        # 设置画布高度
        image_canvas.config(height=height)
    
    image_canvas.bind("<Configure>", maintain_aspect_ratio)
    
    # 图片标签（初始显示）
    image_label = tk.Label(image_canvas, text="请选择一张图片或开始绘制河流", bg='#F5F5F5', fg='gray')
    # 标签位置会随着画布大小动态调整
    image_canvas.label_window = image_canvas.create_window(0, 0, window=image_label)
    
    # 更新标签位置到画布中心
    def update_label_position(event=None):
        width = image_canvas.winfo_width()
        height = image_canvas.winfo_height()
        image_canvas.coords(image_canvas.label_window, width//2, height//2)
    
    image_canvas.bind("<Configure>", lambda e: [maintain_aspect_ratio(e), update_label_position(e)], add="+")
    
    # 绑定绘制事件到画布
    image_canvas.bind("<Button-1>", canvas_start_drawing)
    image_canvas.bind("<B1-Motion>", canvas_draw_line)
    image_canvas.bind("<ButtonRelease-1>", canvas_stop_drawing)
    
    # 图片下方区域
    bottom_frame = tk.Frame(left_frame, bg='white')
    bottom_frame.pack(fill=tk.X, padx=10, pady=5)
    
    # 保存底图按钮（左上角）
    save_base_btn = tk.Button(
        bottom_frame,
        text="保存底图",
        command=save_base_image,
        font=('微软雅黑', 10),
        bg='#9C27B0',
        fg='white',
        padx=15,
        pady=3,
        state=tk.NORMAL  # 一直启用
    )
    save_base_btn.pack(side=tk.LEFT)
    
    # 图片信息（右侧）
    info_label = tk.Label(bottom_frame, text="", bg='white', fg='gray', font=('Arial', 10))
    info_label.pack(side=tk.LEFT, padx=10)

def create_right_panel(parent):
    """创建右侧面板（输出）"""
    global result_label, result_canvas, process_btn, save_btn, naturalize_var, method_var
    # result_label: 用于显示处理后的结果图片
    # result_canvas: 右侧面板的画布对象（显示结果）
    # process_btn: 处理按钮，点击后执行蓝色边界提取
    # save_btn: 保存按钮，处理完成后启用，用于保存结果
    # naturalize_var: 河岸自然化开关，控制是否启用河岸自然化处理
    # method_var: 河岸处理方法选择，决定使用哪种自然化算法
    
    right_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=2)
    parent.add(right_frame, minsize=400)    #将右侧面板添加到PanedWindow，最小宽度400像素
    
    # 顶部标题和按钮区域
    top_frame = tk.Frame(right_frame, bg='white')
    top_frame.pack(fill=tk.X, padx=10, pady=10)
    
    # 标题
    title_label = tk.Label(top_frame, text="处理结果", font=('微软雅黑', 16, 'bold'), bg='white')
    title_label.pack(side=tk.LEFT)
    
    # 处理按钮
    process_btn = tk.Button(
        top_frame, 
        text="开始生成", 
        command=process_image,
        font=('微软雅黑', 12),
        bg='#2196F3',
        fg='white',
        padx=20,
        pady=5,
        state=tk.DISABLED
    )
    process_btn.pack(side=tk.RIGHT)
    
    # 结果图片显示区域与画布区域一致 (16:9比例，横向可拉伸，与左侧相同)
    result_canvas = tk.Canvas(
        right_frame,
        bg='#F5F5F5',
        highlightthickness=0,
        relief='solid',
        bd=1
    )
    result_canvas.pack(fill=tk.X, padx=10, pady=(0, 10))
    
    # 绑定窗口大小改变事件，保持16:9比例
    def maintain_result_aspect_ratio(event=None):
        # 获取当前宽度
        width = result_canvas.winfo_width()
        # 计算16:9比例的高度
        height = int(width * 9 / 16)
        # 设置画布高度
        result_canvas.config(height=height)
    
    result_canvas.bind("<Configure>", maintain_result_aspect_ratio)
    
    # 结果图片标签
    result_label = tk.Label(result_canvas, text="处理结果将显示在这里", bg='#F5F5F5', fg='gray')
    # 标签位置会随着画布大小动态调整
    result_canvas.label_window = result_canvas.create_window(0, 0, window=result_label)
    
    # 更新标签位置到画布中心
    def update_result_label_position(event=None):
        width = result_canvas.winfo_width()
        height = result_canvas.winfo_height()
        result_canvas.coords(result_canvas.label_window, width//2, height//2)
    
    result_canvas.bind("<Configure>", lambda e: [maintain_result_aspect_ratio(e), update_result_label_position(e)], add="+")
    
    # 河岸自然化设置区域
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
    global original_image, image_canvas, info_label, process_btn
    # original_image: 存储用户选择的图片文件（OpenCV格式）
    # image_canvas: 更新显示上传的图片
    # info_label: 更新显示图片信息（尺寸等）
    # process_btn: 启用处理按钮，允许用户开始处理
    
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
            
            # 显示图片到画布
            display_image_on_canvas(original_image, image_canvas)
            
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

def display_image_on_canvas(image, canvas_widget):
    """在画布中显示图片（动态居中）"""
    # 清除画布
    canvas_widget.delete("all")
    
    # 获取画布实际尺寸
    canvas_widget.update()
    canvas_width = canvas_widget.winfo_width()
    canvas_height = canvas_widget.winfo_height()
    
    # 调整图片大小以适应显示区域（放到最大）
    height, width = image.shape[:2]
    ratio = min(canvas_width/width, canvas_height/height)
    new_width = int(width * ratio)
    new_height = int(height * ratio)
    
    # 调整图片大小
    resized_image = cv2.resize(image, (new_width, new_height))
    
    # 转换颜色空间（BGR -> RGB）
    rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
    
    # 转换为PIL图片
    pil_image = Image.fromarray(rgb_image)
    photo = ImageTk.PhotoImage(pil_image)
    
    # 在画布中央显示图片（动态居中）
    canvas_widget.create_image(canvas_width//2, canvas_height//2, image=photo, anchor=tk.CENTER)
    canvas_widget.image = photo  # 保持引用

def process_image():
    """处理图片，提取蓝色边界"""
    global original_image, processed_image, result_canvas, save_btn, naturalize_var, method_var, bank_processor, is_drawing_mode
    # original_image: 读取用户上传的原始图片
    # processed_image: 存储处理后的结果图片
    # result_canvas: 更新显示处理结果
    # save_btn: 处理完成后启用保存按钮
    # naturalize_var: 获取用户是否启用河岸自然化的选择
    # method_var: 获取用户选择的河岸处理方法
    # bank_processor: 使用河岸处理器执行自然化算法
    
    # 如果正在绘制模式，自动结束绘制
    if is_drawing_mode:
        finish_drawing_mode()
    
    if original_image is None:
        messagebox.showwarning("警告", "请先选择一张图片或绘制河流")
        return
    
    try:
        # 获取参数
        naturalize_enabled = naturalize_var.get()
        method = method_var.get()
        
        # 处理图片（使用默认参数）
        processed_image = extract_black_boundaries_with_naturalization(
            original_image, naturalize_enabled, method
        )
        
        # 显示结果到画布
        display_image_on_canvas(processed_image, result_canvas)
        
        # 启用保存按钮
        save_btn.config(state=tk.NORMAL)
        
        messagebox.showinfo("成功", "黑色边界提取完成！")
        
    except Exception as e:
        messagebox.showerror("错误", f"处理图片时出错: {str(e)}")

def extract_black_boundaries_with_naturalization(image, naturalize_enabled=True, method='mixed'):
    """提取黑色区域边界并可选地进行河岸自然化"""
    # 转换为灰度图像
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 定义黑色阈值（纯黑色或接近黑色）
    # 使用较低的阈值来检测黑色区域
    black_threshold = 50  # 像素值低于50的认为是黑色
    _, black_mask = cv2.threshold(gray, black_threshold, 255, cv2.THRESH_BINARY_INV)
    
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
        if area < 100:  # 使用固定的最小面积阈值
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
    # processed_image: 获取处理后的图片数据，保存到用户指定的文件
    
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

def save_base_image():
    """保存底图（直接截取画框区域的内容）"""
    global image_canvas
    
    # 检测画框中是否有内容
    has_content = False
    items = image_canvas.find_all()
    for item in items:
        item_type = image_canvas.type(item)
        if item_type == "line" or item_type == "image":
            has_content = True
            break
    
    # 如果没有内容，提示用户
    if not has_content:
        messagebox.showwarning("提示", "画框中没有内容，请先导入图片或绘制河流")
        return
    
    # 保存文件对话框
    file_path = filedialog.asksaveasfilename(
        title="保存底图",
        defaultextension=".png",
        filetypes=[
            ("PNG文件", "*.png"),
            ("JPEG文件", "*.jpg"),
            ("BMP文件", "*.bmp"),
            ("所有文件", "*.*")
        ]
    )
    
    if file_path:
        try:
            # 更新画布
            image_canvas.update()
            
            # 定位左侧画框的位置
            x = root.winfo_rootx() + image_canvas.winfo_x()
            y = root.winfo_rooty() + image_canvas.winfo_y()
            x1 = x + image_canvas.winfo_width()
            y1 = y + image_canvas.winfo_height()
            
            # 截取画框区域的内容
            from PIL import ImageGrab
            screenshot = ImageGrab.grab(bbox=(x, y, x1, y1))
            
            # 保存图片
            screenshot.save(file_path)
            messagebox.showinfo("成功", f"底图已保存到: {file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"保存文件时出错: {str(e)}")

def start_drawing_mode():
    """开始绘制模式"""
    global is_drawing_mode, image_canvas, image_label
    
    is_drawing_mode = True
    # 隐藏提示文字
    image_canvas.delete("all")

def finish_drawing_mode():
    """完成绘制模式"""
    global is_drawing_mode, original_image, process_btn
    
    is_drawing_mode = False
    
    # 获取画布内容并转换为图像
    image_canvas.update()
    
    # 获取画布尺寸
    canvas_width = image_canvas.winfo_width()
    canvas_height = image_canvas.winfo_height()
    
    # 创建白色背景图像
    original_image = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255
    
    # 获取画布上的所有绘制内容
    items = image_canvas.find_all()
    for item in items:
        if image_canvas.type(item) == "line":
            coords = image_canvas.coords(item)
            if len(coords) >= 4:
                x1, y1, x2, y2 = coords[:4]
                # 在OpenCV图像上绘制黑色线条
                cv2.line(original_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), 3)
    
    # 启用处理按钮
    process_btn.config(state=tk.NORMAL)

def update_brush_size(value):
    """更新画笔大小"""
    global current_brush_size
    current_brush_size = int(value)

def canvas_start_drawing(event):
    """在画布上开始绘制"""
    global is_drawing, last_x, last_y
    if is_drawing_mode:
        is_drawing = True
        last_x = event.x
        last_y = event.y

def canvas_draw_line(event):
    """在画布上绘制线条"""
    global is_drawing, last_x, last_y, current_brush_size
    if is_drawing and is_drawing_mode:
        # 获取画布尺寸
        canvas_width = image_canvas.winfo_width()
        canvas_height = image_canvas.winfo_height()
        
        # 限制坐标在画布范围内
        x = max(0, min(event.x, canvas_width))
        y = max(0, min(event.y, canvas_height))
        
        # 绘制黑色线条（画笔大小直接对应像素值，25-200范围）
        image_canvas.create_line(
            last_x, last_y, x, y,
            fill='black', width=current_brush_size, capstyle=tk.ROUND
        )
        last_x = x
        last_y = y

def canvas_stop_drawing(event):
    """在画布上停止绘制"""
    global is_drawing
    is_drawing = False

def clear_canvas():
    """清空画布"""
    global image_canvas, is_drawing_mode
    image_canvas.delete("all")
    # 如果正在绘制模式，退出绘制模式
    if is_drawing_mode:
        finish_drawing_mode()

def start_drawing(event):
    """开始绘制"""
    global is_drawing, last_x, last_y
    is_drawing = True
    last_x = event.x
    last_y = event.y

def draw_line(event):
    """绘制线条"""
    global is_drawing, last_x, last_y
    if is_drawing:
        # 绘制黑色线条
        drawing_canvas.create_line(
            last_x, last_y, event.x, event.y,
            fill='black', width=3, capstyle=tk.ROUND
        )
        last_x = event.x
        last_y = event.y

def stop_drawing(event):
    """停止绘制"""
    global is_drawing
    is_drawing = False

def clear_drawing():
    """清除绘图"""
    drawing_canvas.delete("all")

def finish_drawing():
    """完成绘制"""
    global drawing_image, original_image
    
    # 获取画布内容并转换为图像
    drawing_canvas.update()
    x = drawing_window.winfo_rootx() + drawing_canvas.winfo_x()
    y = drawing_window.winfo_rooty() + drawing_canvas.winfo_y()
    x1 = x + drawing_canvas.winfo_width()
    y1 = y + drawing_canvas.winfo_height()
    
    # 截取画布图像
    from PIL import ImageGrab
    image = ImageGrab.grab(bbox=(x, y, x1, y1))
    
    # 转换为OpenCV格式
    drawing_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    original_image = drawing_image.copy()
    
    # 更新主界面显示
    display_image(original_image, image_label)
    
    # 启用处理按钮
    process_btn.config(state=tk.NORMAL)
    
    # 关闭绘图窗口
    drawing_window.destroy()
    
    messagebox.showinfo("成功", "河流绘制完成！")

def main():
    """主函数"""
    create_main_window()
    root.mainloop()

if __name__ == "__main__":
    main()
