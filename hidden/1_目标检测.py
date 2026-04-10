# pages/1_目标检测.py
import streamlit as st
import settings
import helper
from pathlib import Path
from PIL import Image
import tempfile
import cv2
import os
import numpy as np
from ultralytics import YOLO

st.set_page_config(
    page_title="目标检测",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 目标检测")
st.markdown("使用 YOLOv8 检测图片/视频中的各种物体")

st.sidebar.header("检测配置")
conf = float(st.sidebar.slider("置信度阈值", 25, 100, 25)) / 100  # 默认25%

# 加载模型
try:
    model = YOLO("weights/yolov8n.pt")
    st.sidebar.success("✅ YOLO模型已加载")
except Exception as e:
    st.error(f"加载模型失败: {e}")
    st.stop()

st.sidebar.header("输入源配置")
file_type = st.sidebar.radio("选择输入类型", settings.sources)

# ==================== 保存函数 ====================
def save_detected_image(image, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image.save(save_path)
    return st.success(f"图片已保存至 {save_path}")

# ==================== 图片处理 ====================
if file_type == settings.image:
    img_file = st.sidebar.file_uploader("上传图片", type=["jpg", "jpeg", "png", "webp", "bmp"])
    
    if img_file:
        uploaded_img = Image.open(img_file)
        st.image(uploaded_img, caption="原始图片", use_column_width=True)
        
        if st.button("开始检测"):
            frame = cv2.cvtColor(np.array(uploaded_img), cv2.COLOR_RGB2BGR)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = model.predict(frame_rgb, conf=conf)
            plot = res[0].plot()[:, :, ::-1]
            st.image(plot, caption="检测结果", use_column_width=True)
            st.session_state.plot = plot
            with st.expander("检测详情"):
                for s in res[0].boxes:
                    st.write(s)
        
        if st.sidebar.button("保存检测结果"):
            if "plot" in st.session_state and st.session_state.plot is not None:
                save_path = os.path.join(settings.img_dir, f"detected_{img_file.name}")
                save_detected_image(Image.fromarray(st.session_state.plot), save_path)
            else:
                st.warning("请先进行检测")

# ==================== 视频处理 ====================
elif file_type == settings.video:
    video_file = st.sidebar.file_uploader("上传视频", type=["mp4", "avi", "mov"])
    
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())
        tfile_path = tfile.name
        
        if st.button("检测视频"):
            cap = cv2.VideoCapture(tfile_path)
            
            # 检查视频是否打开成功
            if not cap.isOpened():
                st.error("无法打开视频文件")
                st.stop()
            
            stframe = st.empty()
            
            # 创建输出视频保存路径
            output_filename = f"detected_{os.path.splitext(video_file.name)[0]}.mp4"
            output_path = os.path.join(settings.video_dir, output_filename)
            os.makedirs(settings.video_dir, exist_ok=True)
            
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress_bar = st.progress(0)
            frame_count = 0
            
            # 显示进度信息
            st.info(f"视频总帧数: {total_frames}, 分辨率: {width}x{height}, 帧率: {fps:.2f}")
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                progress_bar.progress(min(frame_count / total_frames, 1.0))
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = model.predict(frame_rgb, conf=conf, verbose=False)
                plot = res[0].plot()
                
                stframe.image(plot, channels="RGB", use_column_width=True)
                out.write(cv2.cvtColor(plot, cv2.COLOR_RGB2BGR))
            
            cap.release()
            out.release()
            
            st.success(f"✅ 检测完成！")
            st.info(f"📁 结果已保存至: {output_path}")
            st.session_state.detected_video_path = output_path
            
            # 显示结果视频
            if os.path.exists(output_path):
                st.video(output_path)
        
        # 下载按钮（在检测按钮外面）
        if st.session_state.get('detected_video_path') and os.path.exists(st.session_state.detected_video_path):
            st.sidebar.success("✅ 检测完成")
            with open(st.session_state.detected_video_path, 'rb') as f:
                st.sidebar.download_button(
                    label="📥 下载检测视频",
                    data=f,
                    file_name=os.path.basename(st.session_state.detected_video_path),
                    mime="video/mp4",
                    use_container_width=True
                )
        
        # 清理临时文件
        try:
            if os.path.exists(tfile_path):
                os.unlink(tfile_path)
        except:
            pass

# ==================== 摄像头处理 ====================
elif file_type == settings.webcam:
    helper.webcam_stream(conf, model)

# ==================== YouTube处理 ====================
elif file_type == settings.youtube:
    helper.play_ytube_video(conf, model)