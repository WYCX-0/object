# pages/2_实例分割.py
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
    page_title="实例分割",
    page_icon="🎨",
    layout="wide",
)

st.title("🎨 实例分割")
st.markdown("使用 YOLOv8-seg 精确分割物体轮廓")

st.sidebar.header("检测配置")
conf = float(st.sidebar.slider("置信度阈值", 25, 100, 25)) / 100

# 加载分割模型
try:
    model = YOLO("weights/yolov8n-seg.pt")
    st.sidebar.success("✅ YOLO分割模型已加载")
except:
    st.warning("下载分割模型中...")
    model = YOLO("yolov8n-seg.pt")
    st.sidebar.success("✅ 分割模型已加载")

st.sidebar.header("输入源配置")
file_type = st.sidebar.radio("选择输入类型", ["图片", "视频"])

def save_segmented_image(image, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image.save(save_path)
    return st.success(f"分割图片已保存至 {save_path}")

# ==================== 图片处理 ====================
if file_type == "图片":
    img_file = st.sidebar.file_uploader("上传图片", type=["jpg", "jpeg", "png", "webp", "bmp"])
    
    if img_file:
        uploaded_img = Image.open(img_file)
        st.image(uploaded_img, caption="原始图片", use_column_width=True)
        
        if st.button("开始分割"):
            frame = cv2.cvtColor(np.array(uploaded_img), cv2.COLOR_RGB2BGR)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = model.predict(frame_rgb, conf=conf)
            plot = res[0].plot()[:, :, ::-1]
            st.image(plot, caption="分割结果", use_column_width=True)
            st.session_state.plot = plot
            with st.expander("检测详情"):
                for s in res[0].boxes:
                    st.write(s)
        
        if st.sidebar.button("保存分割结果"):
            if "plot" in st.session_state and st.session_state.plot is not None:
                save_path = os.path.join(settings.img_dir, f"segmented_{img_file.name}")
                save_segmented_image(Image.fromarray(st.session_state.plot), save_path)
            else:
                st.warning("请先进行分割")

# ==================== 视频处理 ====================
else:
    video_file = st.sidebar.file_uploader("上传视频", type=["mp4", "avi", "mov"])
    
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())
        tfile_path = tfile.name
        
        if st.button("分割视频"):
            cap = cv2.VideoCapture(tfile_path)
            
            if not cap.isOpened():
                st.error("无法打开视频文件")
                st.stop()
            
            stframe = st.empty()
            
            output_filename = f"segmented_{os.path.splitext(video_file.name)[0]}.mp4"
            output_path = os.path.join(settings.video_dir, output_filename)
            os.makedirs(settings.video_dir, exist_ok=True)
            
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress_bar = st.progress(0)
            frame_count = 0
            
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
            
            st.success(f"✅ 分割完成！")
            st.info(f"📁 结果已保存至: {output_path}")
            st.session_state.segmented_video_path = output_path
            
            if os.path.exists(output_path):
                st.video(output_path)
        
        # 下载按钮
        if st.session_state.get('segmented_video_path') and os.path.exists(st.session_state.segmented_video_path):
            st.sidebar.success("✅ 分割完成")
            with open(st.session_state.segmented_video_path, 'rb') as f:
                st.sidebar.download_button(
                    label="📥 下载分割视频",
                    data=f,
                    file_name=os.path.basename(st.session_state.segmented_video_path),
                    mime="video/mp4",
                    use_container_width=True
                )
        
        try:
            if os.path.exists(tfile_path):
                os.unlink(tfile_path)
        except:
            pass