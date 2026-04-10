"""
停车位检测模块 - 使用训练好的 YOLO 模型
自动识别：空车位、有车车位、违停车辆
"""
import cv2
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Point
import datetime

class ParkingLaneDetector:
    def __init__(self, model_path='weights/parking_best.pt'):
        """初始化检测器"""
        self.model = YOLO(model_path)
        self.empty_spots = []      # 空车位（类别0）
        self.occupied_spots = []   # 有车车位（类别1）
        self.violations = []       # 违停车辆
        
    def detect_parking_spots(self, image):
        """
        检测停车位，返回所有车位多边形
        """
        results = self.model(image, conf=0.1)
        
        self.empty_spots = []
        self.occupied_spots = []
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                # 转换为多边形（矩形四个角点）
                polygon = np.array([
                    [x1, y1], [x2, y1],
                    [x2, y2], [x1, y2]
                ], dtype=np.int32)
                
                spot_info = {
                    'polygon': polygon,
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': conf
                }
                
                if cls == 0:  # 空车位
                    self.empty_spots.append(spot_info)
                elif cls == 1:  # 有车车位
                    self.occupied_spots.append(spot_info)
        
        # 返回所有车位（用于绘制）
        all_spots = self.empty_spots + self.occupied_spots
        return [s['polygon'] for s in all_spots]
    
    def detect_violations(self, image, vehicle_model=None):
        """
        检测违停车辆
        违停定义：车辆不在任何车位内
        """
        # 先检测车位
        self.detect_parking_spots(image)
        
        # 收集所有车位的多边形
        all_polygons = [s['polygon'] for s in self.empty_spots] + \
                       [s['polygon'] for s in self.occupied_spots]
        
        # 如果没有车位，返回空
        if not all_polygons:
            self.violations = []
            return []
        
        # 如果没有车辆模型，返回空
        if vehicle_model is None:
            self.violations = []
            return []
        
        # 检测车辆
        results = vehicle_model(image, conf=0.25)
        violations = []
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                # 只检测车辆类（car, motorcycle, bus, truck）
                if cls in [2, 3, 5, 7]:
                    # 车辆底部中心点（更贴近地面）
                    vehicle_center = Point((x1 + x2) / 2, y2)
                    
                    # 检查是否在任何车位内
                    is_in_parking = False
                    for polygon in all_polygons:
                        # 使用 cv2.pointPolygonTest，负数表示在外面
                        result = cv2.pointPolygonTest(
                            polygon.astype(np.int32), 
                            (vehicle_center.x, vehicle_center.y), 
                            False
                        )
                        if result >= 0:  # 点在多边形内或边上
                            is_in_parking = True
                            break
                    
                    if not is_in_parking:
                        violations.append({
                            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'center': [float(vehicle_center.x), float(vehicle_center.y)],
                            'confidence': conf
                        })
        
        self.violations = violations
        return violations
    
    def draw_parking_spots(self, image):
        """
        绘制检测结果
        绿色 = 空车位
        红色 = 有车车位
        蓝色 = 违停车辆
        """
        img_copy = image.copy()
        
        # 绘制空车位（绿色）
        for spot in self.empty_spots:
            pts = spot['polygon'].reshape((-1, 1, 2)).astype(np.int32)
            cv2.polylines(img_copy, [pts], True, (0, 255, 0), 2)
            # 添加文字
            cv2.putText(img_copy, "Empty", (int(spot['bbox'][0]), int(spot['bbox'][1])-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # 绘制有车车位（红色）
        for spot in self.occupied_spots:
            pts = spot['polygon'].reshape((-1, 1, 2)).astype(np.int32)
            cv2.polylines(img_copy, [pts], True, (0, 0, 255), 2)
            cv2.putText(img_copy, "Occupied", (int(spot['bbox'][0]), int(spot['bbox'][1])-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # 绘制违停车辆（蓝色框）
        for v in self.violations:
            x1, y1, x2, y2 = v['bbox']
            cv2.rectangle(img_copy, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            cv2.putText(img_copy, "Violation", (int(x1), int(y1)-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        return img_copy
    
    def get_statistics(self):
        """获取统计信息"""
        return {
            'empty_count': len(self.empty_spots),
            'occupied_count': len(self.occupied_spots),
            'total_count': len(self.empty_spots) + len(self.occupied_spots),
            'violation_count': len(self.violations)
        }
    
    def export_json(self):
        """导出 JSON 格式结果"""
        return {
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'statistics': self.get_statistics(),
            'empty_spots': [{
                'bbox': s['bbox'],
                'confidence': s['confidence']
            } for s in self.empty_spots],
            'occupied_spots': [{
                'bbox': s['bbox'],
                'confidence': s['confidence']
            } for s in self.occupied_spots],
            'violations': self.violations
        }
    
    def is_in_parking_spot(self, bbox):
        """判断车辆是否在车位内（兼容旧接口）"""
        if not self.occupied_spots and not self.empty_spots:
            return False
        
        cx = (bbox[0] + bbox[2]) / 2
        cy = bbox[3]
        
        for spot in self.empty_spots + self.occupied_spots:
            result = cv2.pointPolygonTest(
                spot['polygon'].astype(np.int32), 
                (cx, cy), 
                False
            )
            if result >= 0:
                return True
        return False
    
    def clear_parking_spots(self):
        """清除检测结果"""
        self.empty_spots = []
        self.occupied_spots = []
        self.violations = []