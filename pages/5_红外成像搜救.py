import os
# 禁用 Ultralytics 联网检查和自动下载
os.environ['ULTRALYTICS_NO_CHECK'] = '1'
os.environ['YOLO_VERBOSE'] = 'False'

import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import datetime

st.set_page_config(page_title="红外搜救", page_icon="🔍", layout="wide")
st.title("🔍 红外搜救模块")
st.markdown("基于YOLOv8的无人机航拍失踪人员检测 & 搜救记录")

# 加载模型（使用自己训练的最佳模型）
@st.cache_resource
def load_model():  
    # 确保路径正确（相对于项目根目录 D:\obi\）
    # 你的 best.pt 位于 D:\obi\search\dataset\best.pt
    model_path = "red/best.pt"
    if not os.path.exists(model_path):
        st.error(f"模型文件不存在: {model_path}")
        return None
    return YOLO(model_path)

model = load_model()
if model is None:
    st.stop()

# 上传媒体文件
media_type = st.radio("选择媒体类型", ["图片", "视频"], horizontal=True)
uploaded_file = st.file_uploader("上传文件", type=["jpg", "jpeg", "png", "mp4", "avi"])

# 保存检测到的人员位置
if "rescue_records" not in st.session_state:
    st.session_state.rescue_records = []

# 检测与显示
if uploaded_file is not None:
    if media_type == "图片":
        img = Image.open(uploaded_file)
        img_np = np.array(img)

        # 推理（模型已训练为只检测 person）
        results = model(img_np)
        res_plotted = results[0].plot()

        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption="原图", use_column_width=True)
        with col2:
            st.image(res_plotted, caption="检测结果（人员）", use_column_width=True)

        # 记录坐标
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            st.session_state.rescue_records.append({
                "时间": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "坐标X中心": (x1+x2)//2,
                "坐标Y中心": (y1+y2)//2,
                "置信度": round(float(box.conf[0]), 2)
            })

    else:
        st.warning("视频模式暂未完全开放，可自行扩展")

# 显示搜救记录
st.markdown("---")
st.subheader("🧭 搜救坐标记录")
if st.session_state.rescue_records:
    df = pd.DataFrame(st.session_state.rescue_records)
    st.dataframe(df, use_container_width=True)

    # 导出报告
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("导出搜救报告", csv, "人员搜救记录.csv", "text/csv")
else:
    st.info("暂无检测记录，上传图片开始搜救")