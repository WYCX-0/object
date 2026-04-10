import streamlit as st
import settings
import tempfile
import cv2
import os
import datetime
import pandas as pd
import json
from ultralytics import YOLO

# 从 utils 导入公共函数
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import SimpleTracker

# 导入车位线检测模块
from parking_lane_detector import ParkingLaneDetector

# ========== 页面配置（与首页统一，赛事风格） ==========
st.set_page_config(
    page_title="车辆违停检测 | SkyEye 系统 | 外包杯参赛作品",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",  # 折叠侧边栏，不再使用
)

# ========== 自定义 CSS（与首页统一，保持一致性） ==========
st.markdown("""

""", unsafe_allow_html=True)

# ========== 页面标题（赛事风格，突出功能与技术） ==========
st.markdown('🚗 车辆违停检测模块', unsafe_allow_html=True)
st.markdown('基于YOLOv8 + 车位线智能识别 | 自动检测违停车辆，生成合规检测报告（外包杯参赛核心功能）', unsafe_allow_html=True)
st.markdown("---")

# ========== 原侧边栏内容迁移至主区域（分容器展示，适配主区域布局） ==========
# 检测配置区（原侧边栏核心内容，主区域顶部展示，分栏优化布局）
with st.container(border=True):
    st.markdown("### ⚙️ 检测配置（外包杯参赛核心参数）")
    st.markdown("---")
    
    # 分栏展示配置项，提升可读性
    col_config1, col_config2 = st.columns(2, gap="large")
    
    with col_config1:
        # 赛事亮点提示
        st.markdown("#### 🎯 赛事技术亮点")
        st.markdown("- AI自动识别车位线，无需手动标注")
        st.markdown("- 支持多区域并发检测，实时违停告警")
        st.markdown("- 检测结果多格式导出，适配工程落地")
        st.markdown("---")
        
        # 检测模式选择
        st.markdown("#### 📋 检测模式")
        detection_mode = st.radio(
            "选择检测模式",
            ["AI自动识别车位线"],
            help="AI模式：基于训练好的车位线检测模型，自动识别车位白线并判断违停（外包杯参赛主推模式）"
        )
    
    with col_config2:
        # 违停配置
        st.markdown("#### ⏱️ 违停检测配置")
        time_threshold = st.slider("违停时间阈值（秒）", 1, 10, 3)
        st.info("车辆在非车位区域停留超过设定时间即判定为违停，可根据实际场景调整")
        st.markdown("---")
        
        # 输入源选择
        st.markdown("#### 📹 输入源")
        source_type = st.radio("选择输入类型", ["图片", "视频"], horizontal=True)
    
    # 加载 YOLO 模型（用于车辆检测，赛事重点展示模型加载稳定性）
    st.markdown("---")
    st.markdown("#### 🧠 模型加载状态")
    try:
        vehicle_model = YOLO("weights/yolov8n.pt")
        st.success("✅ 车辆检测模型（YOLOv8）已加载成功")
    except Exception as e:
        st.error(f"加载车辆模型失败: {e}")
        st.warning("请确保 weights 目录下存在 yolov8n.pt 模型文件（外包杯参赛需保证模型可正常加载）")

# ========== Session State 初始化 ====================
if "video_processed" not in st.session_state:
    st.session_state.video_processed = False
if "output_video_path" not in st.session_state:
    st.session_state.output_video_path = None
if "violations_json_path" not in st.session_state:
    st.session_state.violations_json_path = None
if "parking_detector" not in st.session_state:
    st.session_state.parking_detector = None

# ========== 图片处理函数（保留核心功能，优化赛事演示性） ====================
def process_image(image, detector, vehicle_model):
    """处理图片：检测车位和违停，适配赛事演示需求"""
    parking_spots = detector.detect_parking_spots(image)
    violations = detector.detect_violations(image, vehicle_model)
    stats = detector.get_statistics()
    result_image = detector.draw_parking_spots(image)
    return result_image, stats, violations, parking_spots

# ========== 视频处理函数（保留核心功能，补充进度展示，赛事友好） ====================
def process_video(video_path, detector, vehicle_model, time_threshold, progress_callback=None):
    """处理视频：检测车位和违停，输出标注视频，适配赛事演示"""
    cap = cv2.VideoCapture(video_path)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 输出视频路径（规范命名，适配赛事展示）
    output_filename = f"违停检测_外包杯参赛演示_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    output_path = os.path.join(settings.video_dir, output_filename)
    os.makedirs(settings.video_dir, exist_ok=True)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    
    # 初始化追踪器
    tracker = SimpleTracker(max_distance=100, max_miss=20)
    vehicle_classes = [2, 3, 5, 7]
    
    track_start_time = {}
    violation_records = []
    frame_count = 0
    
    # 车位线缓存（每30帧重新识别一次，提高效率，赛事演示更流畅）
    parking_spots_cache = None
    cache_frame = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        if progress_callback:
            progress_callback(frame_count / total_frames)
        
        # 每30帧重新识别车位线
        if parking_spots_cache is None or frame_count - cache_frame >= 30:
            parking_spots_cache = detector.detect_parking_spots(frame)
            cache_frame = frame_count
        
        # 绘制车位
        frame = detector.draw_parking_spots(frame)
        
        # 检测车辆（降低verbose，避免输出冗余信息，赛事演示更整洁）
        results = vehicle_model.predict(frame, conf=0.1, iou=0.5, imgsz=640, verbose=False)
        
        vehicle_boxes = []
        vehicle_centers = []
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            cls = results[0].boxes.cls.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            
            for box, c, conf_val in zip(boxes, cls, confs):
                if c in vehicle_classes and conf_val > 0.2:
                    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    vehicle_boxes.append(box)
                    vehicle_centers.append(center)
        
        if vehicle_centers:
            track_ids = tracker.update(vehicle_centers, frame_count)
            
            for box, center, track_id in zip(vehicle_boxes, vehicle_centers, track_ids):
                is_in_parking = detector.is_in_parking_spot(box)
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                if not is_in_parking:
                    if track_id not in track_start_time:
                        track_start_time[track_id] = frame_count / fps
                    stay_time = (frame_count / fps) - track_start_time[track_id]
                    
                    if stay_time >= time_threshold:
                        color = (0, 0, 255)
                        label = f"违停 ID:{track_id} {stay_time:.1f}s"
                        
                        existing = [v for v in violation_records if v["track_id"] == track_id]
                        if not existing:
                            violation_records.append({
                                "track_id": int(track_id),
                                "first_detected": timestamp,
                                "stay_time": round(stay_time, 1),
                                "center": [float(center[0]), float(center[1])],
                                "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                            })
                    else:
                        color = (0, 165, 255)
                        label = f"预警 ID:{track_id} {stay_time:.1f}s"
                else:
                    if track_id in track_start_time:
                        del track_start_time[track_id]
                    color = (0, 255, 0)
                    label = f"合规 ID:{track_id}"
                
                cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
                cv2.putText(frame, label, (int(box[0]), int(box[1])-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.circle(frame, (int(center[0]), int(center[1])), 4, color, -1)
        
        out.write(frame)
    
    cap.release()
    out.release()
    
    # 保存违停记录到JSON（规范格式，赛事演示可直接导出）
    json_path = None
    if violation_records:
        json_path = os.path.join(settings.video_dir, f"违停记录_外包杯参赛演示_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(violation_records, f, ensure_ascii=False, indent=2)
    
    stats = detector.get_statistics()
    
    return output_path, json_path, violation_records, stats

# ========== UI 界面（外包杯获奖风格，清晰、专业、交互友好） ====================

# 上传文件（赛事演示重点，提示清晰）
st.markdown("---")
st.markdown("### 📤 文件上传")
if source_type == "图片":
    uploaded_file = st.file_uploader("上传图片（支持jpg/jpeg/png）", type=['jpg', 'jpeg', 'png'])
else:
    uploaded_file = st.file_uploader("上传视频（支持mp4/avi/mov）", type=['mp4', 'avi', 'mov'])

if uploaded_file:
    # 临时保存文件
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4' if source_type == "视频" else '.jpg')
    tfile.write(uploaded_file.read())
    tfile_path = tfile.name
    
    if source_type == "图片":
        # 读取图片
        image = cv2.imread(tfile_path)
        
        # 显示原图（赛事演示，布局整洁）
        st.subheader("📷 原图预览")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
        
        # 初始化检测器（赛事重点，提示模型加载状态）
        if st.session_state.parking_detector is None:
            try:
                st.session_state.parking_detector = ParkingLaneDetector("weights/parking_best_v2.pt")
                st.success("✅ 车位检测模型（parking_best_v2.pt）加载成功（外包杯参赛模型）")
            except Exception as e:
                st.error(f"加载车位检测模型失败: {e}")
                st.warning("请确保 weights 目录下存在 parking_best_v2.pt 模型文件")
        
        # 预览车位识别（赛事演示，突出AI自动识别能力）
        if st.button("🔍 预览车位识别（AI自动识别）", use_container_width=True):
            with st.spinner("AI正在自动识别车位线...（外包杯参赛核心技术演示）"):
                if st.session_state.parking_detector:
                    parking_spots = st.session_state.parking_detector.detect_parking_spots(image)
                    preview_img = st.session_state.parking_detector.draw_parking_spots(image)
                    st.image(cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
                            caption=f"AI自动识别到 {len(parking_spots)} 个车位", use_container_width=True)
                    
                    stats = st.session_state.parking_detector.get_statistics()
                    st.info(f"📊 空车位: {stats['empty_count']} | 有车车位: {stats['occupied_count']} | 总计: {stats['total_count']}")
        
        # 开始检测（赛事核心演示环节，突出功能完整性）
        if st.button("🔍 开始违停检测（核心功能演示）", type="primary", use_container_width=True):
            with st.spinner("检测中...（包含车位识别+违停判断，适配外包杯赛事演示）"):
                if st.session_state.parking_detector:
                    result_image, stats, violations, parking_spots = process_image(
                        image, st.session_state.parking_detector, vehicle_model
                    )
                    
                    # 显示结果（赛事演示，突出对比效果）
                    st.subheader("📊 违停检测结果")
                    st.image(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB), use_container_width=True)
                    
                    # 下载图片按钮（赛事落地性展示）
                    result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
                    is_success, buffer = cv2.imencode(".jpg", result_image_rgb)
                    if is_success:
                        st.download_button(
                            label="📥 下载检测结果图片（外包杯演示用）",
                            data=buffer.tobytes(),
                            file_name=f"违停检测结果_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
                            mime="image/jpeg"
                        )
                    
                    # 统计信息卡片（赛事亮点，直观展示检测效果）
                    st.subheader("📈 车位与违停统计（评委重点关注）")
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("总车位数", stats['total_count'])
                    col2.metric("空车位", stats['empty_count'], delta="可用", delta_color="normal")
                    col3.metric("已停车辆", stats['occupied_count'], delta="已占用", delta_color="normal")
                    col4.metric("违停车辆", stats['violation_count'], delta="违规", delta_color="inverse")
                    
                    # 违停车辆表格（赛事演示，展示数据完整性）
                    if stats['violation_count'] > 0:
                        st.subheader("🚨 违停车辆详情（可导出）")
                        df_violations = pd.DataFrame([{
                            "序号": i+1,
                            "时间": v['timestamp'],
                            "位置X": f"{v['center'][0]:.0f}",
                            "位置Y": f"{v['center'][1]:.0f}",
                            "置信度": f"{v.get('confidence', 0.9):.2f}"
                        } for i, v in enumerate(st.session_state.parking_detector.violations)])
                        st.dataframe(df_violations, use_container_width=True)
                    else:
                        st.success("✅ 未检测到违停车辆（演示效果）")
                    
                    # 空车位/已停车辆表格（补充数据完整性，赛事加分）
                    if stats['empty_count'] > 0:
                        st.subheader("🟢 空车位列表")
                        empty_data = [{
                            "序号": i+1,
                            "位置X": f"{spot['bbox'][0]:.0f}",
                            "位置Y": f"{spot['bbox'][1]:.0f}",
                            "宽度": f"{spot['bbox'][2]-spot['bbox'][0]:.0f}",
                            "高度": f"{spot['bbox'][3]-spot['bbox'][1]:.0f}"
                        } for i, spot in enumerate(st.session_state.parking_detector.empty_spots)]
                        df_empty = pd.DataFrame(empty_data)
                        st.dataframe(df_empty, use_container_width=True)
                    
                    if stats['occupied_count'] > 0:
                        st.subheader("🔴 已停车辆列表")
                        occupied_data = [{
                            "序号": i+1,
                            "位置X": f"{spot['bbox'][0]:.0f}",
                            "位置Y": f"{spot['bbox'][1]:.0f}",
                            "宽度": f"{spot['bbox'][2]-spot['bbox'][0]:.0f}",
                            "高度": f"{spot['bbox'][3]-spot['bbox'][1]:.0f}"
                        } for i, spot in enumerate(st.session_state.parking_detector.occupied_spots)]
                        df_occupied = pd.DataFrame(occupied_data)
                        st.dataframe(df_occupied, use_container_width=True)
                    
                    # 导出完整 JSON（赛事落地性，评委关注数据可导出）
                    json_data = st.session_state.parking_detector.export_json()
                    json_str = json.dumps(json_data, ensure_ascii=False, indent=2, default=str)
                    st.download_button(
                        label="📥 导出完整检测报告 (JSON)（外包杯参赛用）",
                        data=json_str,
                        file_name=f"违停检测报告_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
    
    else:  # 视频处理（赛事演示，突出实时性）
        # 显示视频信息
        cap_preview = cv2.VideoCapture(tfile_path)
        ret, first_frame = cap_preview.read()
        cap_preview.release()
        
        if ret:
            st.subheader("🎬 视频预览（第一帧）")
            st.image(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB), caption="视频第一帧预览", use_container_width=True)
            st.info(f"视频将逐帧处理，处理完成后会显示结果和下载链接（外包杯赛事演示）")
        
        # 初始化检测器
        if st.session_state.parking_detector is None:
            try:
                st.session_state.parking_detector = ParkingLaneDetector("weights/parking_best_v2.pt")
                st.success("✅ 车位检测模型加载成功")
            except Exception as e:
                st.error(f"加载模型失败: {e}")
        
        # 开始检测视频（赛事核心演示，突出实时处理能力）
        if st.button("🔍 开始检测视频（核心功能演示）", type="primary", use_container_width=True):
            if st.session_state.parking_detector:
                with st.spinner("正在处理视频，请稍候...（边缘端实时推理演示，适配外包杯赛事）"):
                    # 进度条（赛事演示，提升交互体验）
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    def update_progress(progress):
                        progress_bar.progress(progress)
                        status_text.text(f"处理进度: {int(progress * 100)}%")
                    
                    # 处理视频
                    output_path, json_path, violations, stats = process_video(
                        tfile_path,
                        st.session_state.parking_detector,
                        vehicle_model,
                        time_threshold,
                        update_progress
                    )
                    
                    status_text.text("处理完成！（外包杯赛事演示成功）")
                    
                    # 显示结果
                    st.success("✅ 视频处理完成！可下载标注视频和违停记录")
                    
                    # 统计信息（评委重点关注）
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("总车位数", stats['total_count'])
                    col2.metric("空车位", stats['empty_count'])
                    col3.metric("已停车辆", stats['occupied_count'])
                    col4.metric("违停车辆", stats['violation_count'])
                    
                    if violations:
                        st.subheader("🚨 违停车辆记录（可导出）")
                        df = pd.DataFrame([{
                            "车辆ID": v["track_id"],
                            "停留时间": f"{v['stay_time']}秒",
                            "首次检测时间": v["first_detected"],
                            "位置X": f"{v['center'][0]:.0f}",
                            "位置Y": f"{v['center'][1]:.0f}"
                        } for v in violations])
                        st.dataframe(df, use_container_width=True)
                        
                        # 下载 JSON（赛事落地性）
                        if json_path and os.path.exists(json_path):
                            with open(json_path, "rb") as f:
                                st.download_button(
                                    label="📥 下载违停记录 (JSON)（外包杯参赛用）",
                                    data=f,
                                    file_name=os.path.basename(json_path),
                                    mime="application/json"
                                )
                    
                    # 下载视频（赛事演示，展示完整功能）
                    if output_path and os.path.exists(output_path):
                        with open(output_path, "rb") as f:
                            st.download_button(
                                label="📥 下载检测视频（外包杯演示用）",
                                data=f,
                                file_name=os.path.basename(output_path),
                                mime="video/mp4"
                            )
    
    # 清理临时文件（规范代码，赛事演示更严谨）
    try:
        if os.path.exists(tfile_path):
            os.unlink(tfile_path)
    except:
        pass

else:
    if source_type == "图片":
        st.info("📷 请上传图片（支持jpg/jpeg/png），开始违停检测演示（外包杯参赛功能）")
    else:
        st.info("🎬 请上传视频（支持mp4/avi/mov），开始违停检测演示（外包杯参赛功能）")