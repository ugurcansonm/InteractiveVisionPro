import cv2
import numpy as np
import os
import time
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

class VideoProcessingEngine:
    """Interactive GUI dashboard binding global convolution filters and dynamic tracking lenses."""
    def __init__(self, root):
        self.root = root
        self.root.title("Interactive Computer Vision Studio")
        
        self.running = True
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        try:
            self.base_dir = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            self.base_dir = os.getcwd()

        try:
            logo_path = os.path.join(self.base_dir, "Camera.png")
            logo_img = tk.PhotoImage(file=logo_path)
            self.root.iconphoto(False, logo_img)
        except Exception:
            pass

        self.video_path = None
        self.cap = None
        
        self.is_playing = False
        self.lens_on = False
        self.local_filter_mode = 1  
        self.global_filter_mode = 0 
        
        self.mouse_x, self.mouse_y = 0, 0
        self.lens_size = 250
        self.frame_width = 1000
        self.frame_height = 600
        
        # Continuous scrolling tuning parameter (bounded 1 to 100)
        self.tuning_param = 50  
        
        # Initialize Histogram of Oriented Gradients (HOG) descriptor for pedestrian boundary parsing
        self.hog_descriptor = cv2.HOGDescriptor()
        self.hog_descriptor.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        self.snapshots_dir = os.path.join(self.base_dir, "snapshots")
        if not os.path.exists(self.snapshots_dir):
            os.makedirs(self.snapshots_dir)

        self.setup_interface_layout()
        
        # Bind interface inputs
        self.root.bind('<Key>', self.handle_key_press)
        self.video_label.bind('<Motion>', self.handle_mouse_move)
        self.video_label.bind('<Button-1>', self.handle_mouse_click)
        
        # Cross-platform mouse wheel scroll events configuration
        self.root.bind('<MouseWheel>', self.handle_mouse_wheel) 
        self.root.bind('<Button-4>', self.handle_mouse_wheel) 
        self.root.bind('<Button-5>', self.handle_mouse_wheel) 
        
        self.current_frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        self.clean_display_frame = None 
        self.notification_timer = 0 
        
        self.update_video_stream()

    def setup_interface_layout(self):
        """Generates frame structures, widgets alignment, and control button arrays."""
        self.video_label = tk.Label(self.root, bg="black")
        self.video_label.pack(pady=5)
        
        btn_frame = tk.Frame(self.root, bg="#2c3e50")
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=10)
        
        btn_style = {
            "font": ("Arial", 10, "bold"), 
            "bg": "#34495e", 
            "fg": "white", 
            "width": 15, 
            "relief": tk.RAISED
        }
        
        tk.Button(btn_frame, text="SELECT VIDEO", command=self.load_video_resource, **btn_style).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="PLAY", command=lambda: setattr(self, 'is_playing', True), **btn_style).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="PAUSE", command=lambda: setattr(self, 'is_playing', False), **btn_style).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="<< 5s", command=lambda: self.skip_timeline(-5), **btn_style).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text=">> 5s", command=lambda: self.skip_timeline(5), **btn_style).pack(side=tk.LEFT, padx=10)

    def load_video_resource(self):
        path = filedialog.askopenfilename(title="Select Video", filetypes=[("Video Assets", "*.mp4 *.avi")])
        if path:
            self.video_path = path
            self.cap = cv2.VideoCapture(self.video_path)
            self.is_playing = False

    def skip_timeline(self, seconds_offset):
        if self.cap:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.cap.get(cv2.CAP_PROP_POS_FRAMES) + (fps * seconds_offset))

    def on_closing(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()

    def handle_key_press(self, event):
        key = event.char.lower()
        if key == 'l': 
            self.lens_on = not self.lens_on
        elif key == 'o': 
            self.global_filter_mode = 0
        elif key == 'h': 
            self.global_filter_mode = 1
        elif key in [str(i) for i in range(1, 8)]:
            if key in ['2', '3'] and self.global_filter_mode != 0: 
                self.global_filter_mode = int(key)
            else:
                self.local_filter_mode = int(key)
        elif event.keysym == 'Escape' or key == 'q':
            self.on_closing()

    def handle_mouse_move(self, event):
        self.mouse_x, self.mouse_y = event.x, event.y

    def handle_mouse_click(self, event):
        self.capture_roi_snapshot()

    def handle_mouse_wheel(self, event):
        # Increment scalar step parameters dynamically via scroll wheel loops
        if event.num == 4 or getattr(event, 'delta', 0) > 0:
            self.tuning_param = min(100, self.tuning_param + 5)
        elif event.num == 5 or getattr(event, 'delta', 0) < 0:
            self.tuning_param = max(1, self.tuning_param - 5)

    def capture_roi_snapshot(self):
        if self.clean_display_frame is None:
            return

        if self.lens_on:
            y1, y2, x1, x2 = self.get_lens_coordinates()
            snapshot_slice = self.clean_display_frame[y1:y2, x1:x2]
        else:
            snapshot_slice = self.clean_display_frame
            
        if snapshot_slice.size > 0:
            filename = os.path.join(self.snapshots_dir, f"capture_{int(time.time())}.jpg")
            cv2.imwrite(filename, snapshot_slice)
            self.notification_timer = 30 

    def get_lens_coordinates(self):
        y1 = max(0, self.mouse_y - self.lens_size // 2)
        y2 = min(self.frame_height, self.mouse_y + self.lens_size // 2)
        x1 = max(0, self.mouse_x - self.lens_size // 2)
        x2 = min(self.frame_width, self.mouse_x + self.lens_size // 2)
        return y1, y2, x1, x2

    def apply_local_filter(self, roi):
        if self.local_filter_mode == 1:  
            thresh = int(self.tuning_param * 1.5)
            return cv2.cvtColor(cv2.bitwise_not(cv2.Canny(roi, thresh, thresh * 3)), cv2.COLOR_GRAY2BGR)
            
        elif self.local_filter_mode == 2:  
            return cv2.bitwise_not(roi)
            
        elif self.local_filter_mode == 3:  
            kernel_size = max(1, (self.tuning_param // 10) * 2 + 1)
            return cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
            
        elif self.local_filter_mode == 4:  
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            combined_edge = cv2.magnitude(sobel_x, sobel_y)
            return cv2.cvtColor(cv2.convertScaleAbs(combined_edge), cv2.COLOR_GRAY2BGR)
            
        elif self.local_filter_mode == 5:  
            kernel_size = max(1, (self.tuning_param // 10) * 2 + 1)
            return cv2.medianBlur(roi, kernel_size)
            
        elif self.local_filter_mode == 6:  
            ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
            ycrcb[:,:,0] = cv2.equalizeHist(ycrcb[:,:,0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            
        elif self.local_filter_mode == 7:
            gamma = self.tuning_param / 50.0 
            inv_gamma = 1.0 / (gamma + 0.0001)