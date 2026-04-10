# wrong_way_detector.py
import math
import json
import csv
from datetime import datetime
from collections import deque

class WrongWayDetector:
    def __init__(self, lane_config=None, min_speed=5, fps=25, stability_frames=3, angle_threshold=90):
        """
        逆行检测器
        lane_config: LaneConfig 对象
        min_speed: 最小位移阈值（像素/帧）
        stability_frames: 需要连续多少帧逆行才记录
        angle_threshold: 方向夹角阈值（度），大于此值算逆行
        """
        self.lane_config = lane_config
        self.min_speed = min_speed
        self.fps = fps
        self.stability_frames = stability_frames
        self.angle_threshold = angle_threshold
        
        # 存储每辆车的轨迹（最近10帧）
        self.trajectories = {}  # {track_id: deque([(x,y), ...])}
        self.wrong_way_records = []
        self.reported_tracks = set()
        self.consecutive_wrong = {}  # {track_id: 连续逆行帧数}
        
    def get_direction_angle(self, points):
        """根据轨迹点计算运动方向角度（度）"""
        if len(points) < 2:
            return None
        
        # 用最近两个点计算方向
        p1 = points[-2]
        p2 = points[-1]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        
        if abs(dx) + abs(dy) < self.min_speed:
            return None
        
        # 计算角度（0-360度）
        angle = math.degrees(math.atan2(dy, dx))
        if angle < 0:
            angle += 360
        return angle
    
    def get_lane_allowed_angle(self, lane):
        """获取车道允许的方向角度范围"""
        direction = lane['direction']
        
        if direction == 'left_to_right':
            # 向右：角度范围 -45° 到 45°
            return (315, 45)  # 跨0度的情况特殊处理
        elif direction == 'right_to_left':
            # 向左：角度范围 135° 到 225°
            return (135, 225)
        elif direction == 'top_to_bottom':
            # 向下：角度范围 45° 到 135°
            return (45, 135)
        elif direction == 'bottom_to_top':
            # 向上：角度范围 225° 到 315°
            return (225, 315)
        elif direction == 'both':
            return None  # 双向不判断
        return None
    
    def is_angle_wrong(self, angle, allowed_range):
        """判断角度是否逆行"""
        if allowed_range is None:
            return False
        
        min_angle, max_angle = allowed_range
        
        # 处理跨0度的情况（如315°-45°）
        if min_angle > max_angle:
            # 正常范围：0° 到 max_angle 或 min_angle 到 360°
            return not (angle <= max_angle or angle >= min_angle)
        else:
            return not (min_angle <= angle <= max_angle)
    
    def update(self, track_id, center, frame_num, timestamp=None):
        """
        更新车辆状态
        返回: (is_wrong_way, speed, record, lane)
        """
        # 获取车辆所在车道
        lane = None
        if self.lane_config:
            lane = self.lane_config.get_lane_by_point(center)
        
        # 没有车道信息，不判断
        if lane is None:
            if track_id in self.trajectories:
                self.trajectories[track_id].append(center)
                if len(self.trajectories[track_id]) > 10:
                    self.trajectories[track_id].popleft()
            return False, 0, None, None
        
        # 初始化轨迹
        if track_id not in self.trajectories:
            self.trajectories[track_id] = deque(maxlen=10)
            self.consecutive_wrong[track_id] = 0
        
        # 添加当前点
        self.trajectories[track_id].append(center)
        traj = self.trajectories[track_id]
        
        # 需要足够多的点才能判断方向
        if len(traj) < self.stability_frames + 1:
            return False, 0, None, lane
        
        # 计算运动方向（用最近5帧的平均方向）
        recent_points = list(traj)[-5:]  # 取最近5帧
        angle = self.get_direction_angle(recent_points)
        
        if angle is None:
            return False, 0, None, lane
        
        # 获取车道允许方向
        allowed_range = self.get_lane_allowed_angle(lane)
        
        # 判断是否逆行
        is_wrong = self.is_angle_wrong(angle, allowed_range)
        
        if is_wrong:
            self.consecutive_wrong[track_id] += 1
        else:
            self.consecutive_wrong[track_id] = 0
        
        # 计算速度
        if len(traj) >= 2:
            p1 = traj[-2]
            p2 = traj[-1]
            speed = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        else:
            speed = 0
        
        # 连续多帧逆行才记录
        if self.consecutive_wrong[track_id] >= self.stability_frames and track_id not in self.reported_tracks:
            self.reported_tracks.add(track_id)
            record = {
                'track_id': track_id,
                'frame_num': frame_num,
                'detect_time': timestamp or datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'center': center,
                'angle': round(angle, 1),
                'speed': round(speed, 2),
                'lane_name': lane['name'],
                'allowed_direction': lane['direction'],
                'consecutive_frames': self.consecutive_wrong[track_id]
            }
            self.wrong_way_records.append(record)
            return True, speed, record, lane
        
        return self.consecutive_wrong[track_id] >= self.stability_frames, speed, None, lane
    
    def get_records(self):
        return self.wrong_way_records
    
    def save_to_json(self, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.wrong_way_records, f, ensure_ascii=False, indent=2)
        return filename
    
    def save_to_csv(self, filename):
        if not self.wrong_way_records:
            return None
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.wrong_way_records[0].keys())
            writer.writeheader()
            writer.writerows(self.wrong_way_records)
        return filename
    
    def print_records(self):
        if not self.wrong_way_records:
            print("暂无逆行记录")
            return
        
        print("\n" + "="*60)
        print("逆行车辆记录")
        print("="*60)
        for r in self.wrong_way_records:
            print(f"车辆ID: {r['track_id']}")
            print(f"  所在车道: {r['lane_name']} (允许方向: {r['allowed_direction']})")
            print(f"  检测时间: {r['detect_time']}")
            print(f"  运动角度: {r['angle']}°")
            print(f"  速度: {r['speed']} 像素/帧")
            print(f"  位置: {r['center']}")
            print("-"*40)
        print(f"总计: {len(self.wrong_way_records)} 辆车逆行")
        print("="*60)