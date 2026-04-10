# lane_config.py
import json
import cv2
import numpy as np

class LaneConfig:
    def __init__(self):
        self.lanes = []  # [{'name': '车道1', 'direction': 'left_to_right', 'area': [(x1,y1),...]}]
        
    def add_lane(self, name, direction, area):
        """添加车道"""
        self.lanes.append({
            'name': name,
            'direction': direction,
            'area': area
        })
    
    def get_lane_by_point(self, point):
        """根据点判断在哪条车道上"""
        for lane in self.lanes:
            if self.point_in_polygon(point, lane['area']):
                return lane
        return None
    
    def point_in_polygon(self, point, polygon):
        """判断点是否在多边形内"""
        x, y = point
        inside = False
        n = len(polygon)
        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i+1) % n]
            if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
                inside = not inside
        return inside
    
    def is_wrong_way(self, track_id, center, dx, dy, lane):
        """
        判断是否逆行
        lane: {'name': '', 'direction': '', 'area': []}
        """
        if lane is None:
            return False
        
        allowed = lane['direction']
        
        # 判断车辆实际运动方向
        if allowed == 'left_to_right':
            # 正常方向：从左向右（dx > 0）
            return dx < 0
        elif allowed == 'right_to_left':
            # 正常方向：从右向左（dx < 0）
            return dx > 0
        elif allowed == 'top_to_bottom':
            # 正常方向：从上向下（dy > 0）
            return dy < 0
        elif allowed == 'bottom_to_top':
            # 正常方向：从下向上（dy < 0）
            return dy > 0
        elif allowed == 'both':
            # 双向车道，不判断逆行
            return False
        
        return False
    
    def save_to_json(self, filename):
        """保存车道配置"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.lanes, f, ensure_ascii=False, indent=2)
    
    def load_from_json(self, filename):
        """加载车道配置"""
        with open(filename, 'r', encoding='utf-8') as f:
            self.lanes = json.load(f)