import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageGrab
from river_bank_processor import RiverBankProcessor
from picture_processor import PictureProcessor
from height_processor import HeightProcessor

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
method_var = None          # 河岸处理方法选择的下拉框变量（noise/smooth/fractal/erosion/mixed）
generate_terrain_var = None # 是否生成地形的复选框变量（True/False）
terrain_type_var = None    # 地形类型选择的下拉框变量（选项一/选项二）
bank_processor = None      # 河岸处理器实例对象，用于执行河岸自然化算法
picture_processor = None   # 图片处理器实例对象，用于执行图片处理
height_processor = None   # 高度处理器实例对象，用于执行高度处理

# 绘图相关全局变量
is_drawing = False         # 是否正在绘制
last_x = 0                 # 上次绘制的x坐标
last_y = 0                 # 上次绘制的y坐标
current_brush_size = 50    # 当前画笔大小
is_drawing_mode = False    # 是否处于绘制模式

def create_main_window():
    """创建主窗口"""
    global root, bank_processor, picture_processor, height_processor
    root = tk.Tk()    #创建一个主对象窗口
    root.title("地形生成器")    #设置窗口标题
    root.geometry("1200x600")    #设置窗口大小
    root.configure(bg='#f0f0f0')    #设置窗口背景颜色
    
    # 初始化河岸处理器
    bank_processor = RiverBankProcessor()    #初始化河岸处理器
    
    # 初始化图片处理器
    picture_processor = PictureProcessor(bank_processor)    #初始化图片处理器
    
    # 初始化高度处理器
    height_processor = HeightProcessor()    #初始化高度处理器
    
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
    global image_label, image_canvas, info_label
    # image_label: 用于显示用户上传的原始图片
    # image_canvas: 支持绘制的画布对象
    # info_label: 用于显示图片的基本信息（如尺寸）
    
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
    global result_label, result_canvas, method_var, generate_terrain_var, terrain_type_var
    # result_label: 用于显示处理后的结果图片
    # result_canvas: 右侧面板的画布对象（显示结果）
    # method_var: 河岸处理方法选择，决定使用哪种自然化算法
    # generate_terrain_var: 是否生成地形的复选框变量
    # terrain_type_var: 地形类型选择变量
    
    right_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=2)
    parent.add(right_frame, minsize=400)    #将右侧面板添加到PanedWindow，最小宽度400像素
    
    # 顶部标题和按钮区域
    top_frame = tk.Frame(right_frame, bg='white')
    top_frame.pack(fill=tk.X, padx=10, pady=10)
    
    # 标题
    title_label = tk.Label(top_frame, text="处理结果", font=('微软雅黑', 16, 'bold'), bg='white')
    title_label.pack(side=tk.LEFT)
    
    # 右侧按钮和选项区域
    right_controls = tk.Frame(top_frame, bg='white')
    right_controls.pack(side=tk.RIGHT)
    
    # 是否生成地形复选框
    generate_terrain_var = tk.BooleanVar(value=False)
    terrain_check = tk.Checkbutton(
        right_controls,
        text="生成地形",
        variable=generate_terrain_var,
        bg='white',
        font=('微软雅黑', 10),
        command=lambda: toggle_terrain_type(generate_terrain_var.get())
    )
    terrain_check.pack(side=tk.LEFT, padx=(0, 10))
    
    # 地形类型选择
    terrain_type_frame = tk.Frame(right_controls, bg='white')
    terrain_type_frame.pack(side=tk.LEFT, padx=(0, 10))
    
    tk.Label(terrain_type_frame, text="地形类型:", bg='white', font=('微软雅黑', 10)).pack(side=tk.LEFT, padx=(0, 5))
    
    terrain_type_var = tk.StringVar(value="选项一")
    terrain_type_combo = ttk.Combobox(
        terrain_type_frame,
        textvariable=terrain_type_var,
        values=["选项一", "选项二"],
        state="disabled",  # 初始禁用
        width=10,
        font=('微软雅黑', 9)
    )
    terrain_type_combo.pack(side=tk.LEFT)
    
    # 地形生成按钮（需要先定义，以便在toggle_terrain_type中引用）
    def on_terrain_process_click():
        """地形生成按钮点击事件"""
        global processed_image, height_processor
        
        # 检查右侧画布是否有内容
        if not check_canvas_has_content(result_canvas):
            messagebox.showwarning("提示", "右侧画框中没有内容，请先点击'河岸生成'")
            return
        
        # 获取右侧画布中的图像
        canvas_image = get_canvas_image(result_canvas)
        if canvas_image is None:
            messagebox.showerror("错误", "无法获取画布图像")
            return
        
        # 获取选择的地形类型
        terrain_type = terrain_type_var.get()
        
        # 根据不同的地形类型调用不同的处理函数
        try:
            if terrain_type == "选项一":
                # 调用地形类型一处理函数
                result_image = height_processor.process_terrain_type_one(canvas_image)
            elif terrain_type == "选项二":
                # 调用地形类型二处理函数
                result_image = height_processor.process_terrain_type_two(canvas_image)
            else:
                # 默认使用类型一
                result_image = height_processor.process_terrain_type_one(canvas_image)
            
            # 显示处理结果
            if result_image is not None:
                processed_image = result_image
                display_image_on_canvas(result_image, result_canvas)
            else:
                messagebox.showerror("错误", "地形处理失败")
                
        except Exception as e:
            messagebox.showerror("错误", f"处理地形时出错: {str(e)}")
    
    terrain_process_btn = tk.Button(
        right_controls,
        text="地形生成",
        command=on_terrain_process_click,
        font=('微软雅黑', 12),
        bg='#4CAF50',
        fg='white',
        padx=20,
        pady=5,
        state=tk.DISABLED  # 初始禁用
    )
    terrain_process_btn.pack(side=tk.LEFT, padx=(0, 10))
    
    # 定义切换地形类型选框启用状态的函数
    def toggle_terrain_type(enabled):
        """切换地形类型选框、地形生成按钮的启用状态和说明显示"""
        if enabled:
            # 启用地形类型下拉框
            terrain_type_combo.config(state="readonly")
            # 启用地形生成按钮
            terrain_process_btn.config(state=tk.NORMAL)
            # 显示地形类型说明
            terrain_desc_frame.pack(fill=tk.X, padx=10, pady=5)
        else:
            # 禁用地形类型下拉框
            terrain_type_combo.config(state="disabled")
            # 禁用地形生成按钮
            terrain_process_btn.config(state=tk.DISABLED)
            # 隐藏地形类型说明
            terrain_desc_frame.pack_forget()
    
    # 处理方法选择
    method_frame = tk.Frame(right_controls, bg='white')
    method_frame.pack(side=tk.LEFT, padx=(0, 10))
    
    tk.Label(method_frame, text="处理方法:", bg='white', font=('微软雅黑', 10)).pack(side=tk.LEFT, padx=(0, 5))
    
    method_var = tk.StringVar(value="mixed")
    method_combo = ttk.Combobox(
        method_frame, 
        textvariable=method_var,
        values=["noise", "smooth", "fractal", "erosion", "mixed"],
        state="readonly",
        width=12,
        font=('微软雅黑', 9)
    )
    method_combo.pack(side=tk.LEFT)
    
    # 处理方法说明字典（提前定义）
    method_descriptions = {
        "noise": "噪声扰动：为河岸边界添加随机噪声，创造自然的不规则形状",
        "smooth": "贝塞尔平滑：使用样条曲线平滑河岸线条，使其更加流畅自然",
        "fractal": "分形细分：通过分形算法细分边界，增加河岸的细节层次",
        "erosion": "侵蚀模拟：模拟真实的河流侵蚀过程，生成更真实的河岸形态",
        "mixed": "混合方法：综合多种算法的优势，提供最佳的自然化效果"
    }
    
    # 处理按钮
    def on_process_click():
        """河岸生成按钮点击事件"""
        global processed_image, original_image
        
        # 检测左侧画框中是否有内容
        if not check_canvas_has_content(image_canvas):
            messagebox.showwarning("提示", "左侧画框中没有内容，请先导入图片或绘制河流")
            return
        
        has_lines = check_canvas_has_lines(image_canvas)
        
        # 如果有绘制内容但还没有生成original_image，先生成
        if has_lines and (original_image is None or is_drawing_mode):
            # 自动结束绘制模式并生成图片
            finish_drawing_mode()
        
        # 获取选择的处理方法
        method = method_var.get()
        
        # 根据不同的处理方法调用不同的处理函数
        try:
            if method == "noise":
                # 调用噪声扰动法
                processed_image = bank_processor.process_with_noise(original_image)
            elif method == "smooth":
                # 调用贝塞尔平滑法
                processed_image = bank_processor.process_with_smooth(original_image)
            elif method == "fractal":
                # 调用分形细分法
                processed_image = bank_processor.process_with_fractal(original_image)
            elif method == "erosion":
                # 调用侵蚀模拟法
                processed_image = bank_processor.process_with_erosion(original_image)
            elif method == "mixed":
                # 调用混合方法
                processed_image = bank_processor.process_with_mixed(original_image)
            else:
                # 默认使用混合方法
                processed_image = bank_processor.process_with_mixed(original_image)
            
            # 显示处理结果
            if processed_image is not None:
                display_image_on_canvas(processed_image, result_canvas)
            else:
                messagebox.showerror("错误", "处理失败，请检查输入图像")
                
        except Exception as e:
            messagebox.showerror("错误", f"处理图片时出错: {str(e)}")
    
    process_btn = tk.Button(
        right_controls, 
        text="河岸生成", 
        command=on_process_click,
        font=('微软雅黑', 12),
        bg='#2196F3',
        fg='white',
        padx=20,
        pady=5,
        state=tk.NORMAL  # 一直启用
    )
    process_btn.pack(side=tk.LEFT)
    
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
    
    # 结果图片下方区域
    result_bottom_frame = tk.Frame(right_frame, bg='white')
    result_bottom_frame.pack(fill=tk.X, padx=10, pady=5)
    
    # 保存结果按钮（左上角）
    save_btn = tk.Button(
        result_bottom_frame, 
        text="保存结果", 
        command=save_result,
        font=('微软雅黑', 10),
        bg='#FF9800',
        fg='white',
        padx=15,
        pady=3,
        state=tk.NORMAL  # 一直启用
    )
    save_btn.pack(side=tk.LEFT)
    
    # 处理方法说明区域（无边框）
    method_desc_frame = tk.Frame(right_frame, bg='white')
    method_desc_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
    
    # 方法名称中文映射
    method_names = {
        "noise": "噪声扰动",
        "smooth": "贝塞尔平滑",
        "fractal": "分形细分",
        "erosion": "侵蚀模拟",
        "mixed": "混合方法"
    }
    
    # 标题（显示当前方法）
    method_title_label = tk.Label(
        method_desc_frame,
        text=f"处理方法 - {method_names['mixed']}",
        bg='white',
        fg='black',
        font=('微软雅黑', 10, 'bold')
    )
    method_title_label.pack(padx=5, pady=(5, 2), anchor=tk.W)
    
    # 说明内容
    method_desc_label = tk.Label(
        method_desc_frame,
        text=method_descriptions["mixed"],
        bg='white',
        fg='#555',
        font=('微软雅黑', 9),
        wraplength=450,
        justify=tk.LEFT
    )
    method_desc_label.pack(padx=5, pady=(0, 5), anchor=tk.W)
    
    # 地形类型说明区域（无边框，初始隐藏）
    terrain_desc_frame = tk.Frame(right_frame, bg='white')
    # 不立即pack，根据勾选状态决定是否显示
    
    # 地形类型说明字典
    terrain_descriptions = {
        "选项一": "生成平缓起伏的丘陵地形，适合表现温和的自然景观",
        "选项二": "生成陡峭崎岖的山地地形，适合表现险峻的自然景观"
    }
    
    # 标题（显示当前地形类型）
    terrain_title_label = tk.Label(
        terrain_desc_frame,
        text="地形类型 - 选项一",
        bg='white',
        fg='black',
        font=('微软雅黑', 10, 'bold')
    )
    terrain_title_label.pack(padx=5, pady=(5, 2), anchor=tk.W)
    
    # 说明内容
    terrain_desc_label = tk.Label(
        terrain_desc_frame,
        text=terrain_descriptions["选项一"],
        bg='white',
        fg='#555',
        font=('微软雅黑', 9),
        wraplength=450,
        justify=tk.LEFT
    )
    terrain_desc_label.pack(padx=5, pady=(0, 5), anchor=tk.W)
    
    # 绑定下拉框选择事件，更新说明
    def update_method_description(event=None):
        """更新处理方法说明和标题"""
        method = method_var.get()
        if method in method_descriptions:
            # 更新标题（显示当前选择的方法）
            method_title_label.config(text=f"处理方法 - {method_names[method]}")
            # 更新说明内容
            method_desc_label.config(text=method_descriptions[method])
    
    def update_terrain_description(event=None):
        """更新地形类型说明和标题"""
        terrain_type = terrain_type_var.get()
        if terrain_type in terrain_descriptions:
            # 更新标题（显示当前选择的地形类型）
            terrain_title_label.config(text=f"地形类型 - {terrain_type}")
            # 更新说明内容
            terrain_desc_label.config(text=terrain_descriptions[terrain_type])
    
    method_combo.bind("<<ComboboxSelected>>", update_method_description)
    terrain_type_combo.bind("<<ComboboxSelected>>", update_terrain_description)

def upload_image():
    """上传图片"""
    global original_image, image_canvas, info_label
    # original_image: 存储用户选择的图片文件（OpenCV格式）
    # image_canvas: 更新显示上传的图片
    # info_label: 更新显示图片信息（尺寸等）
    
    file_path = filedialog.askopenfilename(
        title="选择图片",
        filetypes=[
            ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif"),
            ("所有文件", "*.*")
        ]
    )
    
    if file_path:
        try:
            # 方法1：尝试使用cv2读取（处理路径中的中文字符）
            # 使用numpy和imdecode来支持中文路径
            with open(file_path, 'rb') as f:
                file_data = np.frombuffer(f.read(), np.uint8)
                original_image = cv2.imdecode(file_data, cv2.IMREAD_COLOR)
            
            # 如果cv2失败，尝试使用PIL读取
            if original_image is None:
                from PIL import Image as PILImage
                pil_image = PILImage.open(file_path)
                
                # 如果是RGBA模式（有透明通道），转换为RGB
                if pil_image.mode == 'RGBA':
                    # 创建白色背景
                    background = PILImage.new('RGB', pil_image.size, (255, 255, 255))
                    # 将PNG粘贴到白色背景上
                    background.paste(pil_image, mask=pil_image.split()[3])  # 使用alpha通道作为mask
                    pil_image = background
                elif pil_image.mode != 'RGB':
                    # 其他模式统一转换为RGB
                    pil_image = pil_image.convert('RGB')
                
                # 转换为OpenCV格式（RGB -> BGR）
                original_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            if original_image is None:
                messagebox.showerror("错误", "无法读取图片文件，请确认文件格式是否正确")
                return
            
            # 显示图片到画布
            display_image_on_canvas(original_image, image_canvas)
            
            # 更新信息
            height, width = original_image.shape[:2]
            info_label.config(text=f"尺寸: {width}x{height} 像素")
            
        except Exception as e:
            messagebox.showerror("错误", f"读取图片时出错: {str(e)}\n请确认图片格式是否正确")

def check_canvas_has_content(canvas):
    """检查画布是否有内容"""
    items = canvas.find_all()
    for item in items:
        item_type = canvas.type(item)
        if item_type in ("line", "image"):
            return True
    return False

def check_canvas_has_lines(canvas):
    """检查画布是否有绘制的线条"""
    items = canvas.find_all()
    for item in items:
        if canvas.type(item) == "line":
            return True
    return False

def get_canvas_image(canvas_widget):
    """
    获取画布中显示的图像内容（直接使用全局变量）
    ================================================
    直接返回全局变量中存储的图像，避免截图导致的DPI和坐标问题。
    这种方法完全准确，且获取的是原始分辨率的图像。
    
    参数：
        canvas_widget: Tkinter Canvas对象（用于检查是否有内容）
    
    返回：
        np.ndarray: OpenCV格式的图像（BGR），如果没有图像则返回None
    
    优势：
        - 完全避免DPI缩放问题
        - 不受窗口位置影响
        - 获取原始分辨率图像
        - 速度快，100%准确
    """
    global processed_image
    
    # 检查画布是否有内容
    if not check_canvas_has_content(canvas_widget):
        return None
    
    # 检查全局变量中是否有处理后的图像
    if processed_image is None:
        return None
    
    # 直接返回全局变量中的图像（原始分辨率）
    return processed_image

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

def save_result():
    """保存处理结果（直接保存图像数据）"""
    global processed_image
    
    # 检查是否有处理结果
    if processed_image is None:
        messagebox.showwarning("警告", "没有可保存的结果，请先点击'河岸生成'")
        return
    
    file_path = filedialog.asksaveasfilename(
        title="保存结果",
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
            # 直接保存processed_image（原始分辨率）
            cv2.imwrite(file_path, processed_image)
            
            # 获取图像尺寸
            height, width = processed_image.shape[:2]
            messagebox.showinfo("成功", f"结果已保存到: {file_path}\n尺寸: {width}x{height} 像素")
        except Exception as e:
            messagebox.showerror("错误", f"保存文件时出错: {str(e)}")

def save_base_image():
    """保存底图（采用图像重生方式）"""
    global image_canvas
    
    # 检测画框中是否有内容
    if not check_canvas_has_content(image_canvas):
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
            
            # 获取画布尺寸
            canvas_width = image_canvas.winfo_width()
            canvas_height = image_canvas.winfo_height()
            
            # 创建白色背景图像
            base_image = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255
            
            # 获取画布上的所有内容并重建
            items = image_canvas.find_all()
            has_lines = False
            
            for item in items:
                item_type = image_canvas.type(item)
                
                # 处理线条
                if item_type == "line":
                    has_lines = True
                    coords = image_canvas.coords(item)
                    # 获取线条宽度
                    width_str = image_canvas.itemcget(item, 'width')
                    width = int(float(width_str)) if width_str else 1
                    
                    # 绘制线条的每一段
                    if len(coords) >= 4:
                        for i in range(0, len(coords)-2, 2):
                            x1, y1 = int(coords[i]), int(coords[i+1])
                            x2, y2 = int(coords[i+2]), int(coords[i+3])
                            cv2.line(base_image, (x1, y1), (x2, y2), (0, 0, 0), width)
            
            # 如果有导入的图片且没有绘制线条，使用original_image
            if original_image is not None and not has_lines:
                # 调整尺寸匹配画布
                base_image = cv2.resize(original_image, (canvas_width, canvas_height))
            elif original_image is not None and has_lines:
                # 如果既有图片又有线条，先放置图片，再绘制线条
                resized_original = cv2.resize(original_image, (canvas_width, canvas_height))
                # 将原始图片作为背景
                base_image = resized_original.copy()
                # 重新绘制所有线条到图片上
                for item in items:
                    if image_canvas.type(item) == "line":
                        coords = image_canvas.coords(item)
                        width_str = image_canvas.itemcget(item, 'width')
                        width = int(float(width_str)) if width_str else 1
                        if len(coords) >= 4:
                            for i in range(0, len(coords)-2, 2):
                                x1, y1 = int(coords[i]), int(coords[i+1])
                                x2, y2 = int(coords[i+2]), int(coords[i+3])
                                cv2.line(base_image, (x1, y1), (x2, y2), (0, 0, 0), width)
            
            # 转换为PIL图片并保存
            pil_image = Image.fromarray(cv2.cvtColor(base_image, cv2.COLOR_BGR2RGB))
            pil_image.save(file_path)
            
            messagebox.showinfo("成功", f"底图已保存到: {file_path}\n尺寸: {pil_image.size}")
        except Exception as e:
            messagebox.showerror("错误", f"保存文件时出错: {str(e)}")

def start_drawing_mode():
    """开始绘制模式"""
    global is_drawing_mode
    
    is_drawing_mode = True
    # 清空画布
    image_canvas.delete("all")

def finish_drawing_mode():
    """
    完成绘制模式并生成图像
    
    Returns:
        np.ndarray: 生成的图像（OpenCV格式），如果失败返回None
    """
    global is_drawing_mode, original_image
    
    is_drawing_mode = False
    
    # 获取画布内容并转换为图像
    image_canvas.update()
    canvas_width = image_canvas.winfo_width()
    canvas_height = image_canvas.winfo_height()
    
    # 创建白色背景图像
    generated_image = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255
    
    # 获取画布上的所有绘制内容
    items = image_canvas.find_all()
    for item in items:
        if image_canvas.type(item) == "line":
            coords = image_canvas.coords(item)
            # 获取线条宽度（保留原始画笔大小）
            width_str = image_canvas.itemcget(item, 'width')
            width = int(float(width_str)) if width_str else 3
            # 绘制所有线段（不只是前4个点）
            if len(coords) >= 4:
                for i in range(0, len(coords)-2, 2):
                    x1, y1 = int(coords[i]), int(coords[i+1])
                    x2, y2 = int(coords[i+2]), int(coords[i+3])
                    cv2.line(generated_image, (x1, y1), (x2, y2), (0, 0, 0), width)
    
    # 更新全局变量
    original_image = generated_image
    
    # 返回生成的图像
    return generated_image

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
    global is_drawing_mode, original_image
    image_canvas.delete("all")
    # 清空图片数据并退出绘制模式
    original_image = None
    is_drawing_mode = False

def main():
    """主函数"""
    create_main_window()
    root.mainloop()

if __name__ == "__main__":
    main()
