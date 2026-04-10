# illegal_parking.py
import json
import csv
from datetime import datetime

class IllegalParkingDetector:
    def __init__(self, forbidden_areas=None, time_threshold=3, fps=25):
        """
        forbidden_areas: 禁停区域列表，每个元素是多边形顶点列表
                        例如: [[(x1,y1),...], [(x1,y1),...]]
        """
        self.forbidden_areas = forbidden_areas or []
        self.time_threshold = time_threshold
        self.fps = fps
        self.vehicle_status = {}
        self.violation_records = []
        self.reported_tracks = set()
        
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
    
    def point_in_any_area(self, point):
        """判断点是否在任何一个禁停区域内"""
        for area in self.forbidden_areas:
            if self.point_in_polygon(point, area):
                return True
        return False
    
    def update(self, track_id, center, frame_num, timestamp=None):
        """
        更新车辆状态
        返回: (is_violating, stay_time, record)
        """
        in_area = self.point_in_any_area(center)
        
        # 初始化车辆状态
        if track_id not in self.vehicle_status:
            self.vehicle_status[track_id] = {
                'first_seen': frame_num,
                'is_violating': False,
                'enter_time': None,
                'enter_frame': None
            }
        
        status = self.vehicle_status[track_id]
        
        if in_area:
            elapsed_frames = frame_num - status['first_seen']
            elapsed_time = elapsed_frames / self.fps
            
            # 记录进入时间
            if status['enter_time'] is None:
                status['enter_time'] = timestamp or frame_num
                status['enter_frame'] = frame_num
            
            # 违停判断
            if elapsed_time >= self.time_threshold and not status['is_violating'] and track_id not in self.reported_tracks:
                status['is_violating'] = True
                self.reported_tracks.add(track_id)
                
                violation_record = {
                    'track_id': track_id,
                    'detect_time': timestamp or datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'frame_num': frame_num,
                    'center': center,
                    'stay_time': round(elapsed_time, 2),
                    'enter_frame': status['enter_frame']
                }
                self.violation_records.append(violation_record)
                return True, elapsed_time, violation_record
            
            return status['is_violating'], elapsed_time, None
        else:
            # 离开区域，重置状态
            status['first_seen'] = frame_num
            status['is_violating'] = False
            status['enter_time'] = None
            status['enter_frame'] = None
            return False, 0, None
    
    def get_violation_records(self):
        return self.violation_records
    
    def save_to_json(self, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.violation_records, f, ensure_ascii=False, indent=2)
        return filename
    
    def save_to_csv(self, filename):
        if not self.violation_records:
            return None
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.violation_records[0].keys())
            writer.writeheader()
            writer.writerows(self.violation_records)
        return filename
    
    def print_violations(self):
        if not self.violation_records:
            print("暂无违停记录")
            return
        
        print("\n" + "="*60)
        print(f"违停车辆记录 (共 {len(self.violation_records)} 辆)")
        print("="*60)
        for record in self.violation_records:
            print(f"车辆ID: {record['track_id']}")
            print(f"  检测时间: {record['detect_time']}")
            print(f"  停留时间: {record['stay_time']} 秒")
            print(f"  位置: {record['center']}")
            print(f"  进入帧: {record['enter_frame']}")
            print("-"*40)
        print("="*60)