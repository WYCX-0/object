# utils.py
import cv2
import numpy as np
import math
import subprocess
import sys
import re

# ==================== 鼠标画线 ====================
def draw_line_on_image(image_path, title):
    """打开窗口让用户画线，返回起点和终点"""
    drawer_script = f"""
import cv2
import sys

img = cv2.imread(r"{image_path}")
temp_img = img.copy()
start_point = None
end_point = None

def mouse_callback(event, x, y, flags, param):
    global start_point, end_point, temp_img
    if event == cv2.EVENT_LBUTTONDOWN:
        if start_point is None:
            start_point = (x, y)
            cv2.circle(temp_img, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(temp_img, "起点", (x+5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            print(f"起点:{{x}},{{y}}")
        else:
            end_point = (x, y)
            cv2.circle(temp_img, (x, y), 5, (0, 0, 255), -1)
            cv2.line(temp_img, start_point, end_point, (0, 255, 255), 2)
            cv2.putText(temp_img, "终点", (x+5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            print(f"终点:{{x}},{{y}}")
            print("DONE")
            cv2.imshow('{title}', temp_img)
            cv2.waitKey(500)
            cv2.destroyAllWindows()
            sys.exit(0)

cv2.namedWindow('{title}')
cv2.setMouseCallback('{title}', mouse_callback)
cv2.putText(temp_img, "点击起点", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

print("READY")
while True:
    cv2.imshow('{title}', temp_img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("CANCELLED")
        break
    elif key == ord('r'):
        temp_img = img.copy()
        start_point = None
        end_point = None
        cv2.putText(temp_img, "点击起点", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        print("RESET")
cv2.destroyAllWindows()
"""
    result = subprocess.run([sys.executable, '-c', drawer_script], capture_output=True, text=True)
    output = result.stdout.strip()
    
    if "DONE" in output:
        match = re.search(r'起点:(\d+),(\d+).*终点:(\d+),(\d+)', output, re.DOTALL)
        if match:
            return (int(match.group(1)), int(match.group(2))), (int(match.group(3)), int(match.group(4)))
    return None, None


# ==================== 鼠标画多边形 ====================
def draw_polygon_on_image(image_path, title):
    """打开窗口让用户画多边形，返回顶点列表"""
    drawer_script = f"""
import cv2
import sys
import numpy as np

img = cv2.imread(r"{image_path}")
temp_img = img.copy()
points = []

def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(temp_img, (x, y), 5, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.line(temp_img, points[-2], points[-1], (0, 255, 0), 2)
        print(f"点{{len(points)}}:{{x}},{{y}}")

cv2.namedWindow('{title}')
cv2.setMouseCallback('{title}', mouse_callback)
cv2.putText(temp_img, "点击顶点画多边形，按c完成，按r重置，按q取消", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

while True:
    cv2.imshow('{title}', temp_img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        if len(points) >= 3:
            pts = np.array(points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(temp_img, [pts], True, (0, 0, 255), 2)
            cv2.imshow('{title}', temp_img)
            cv2.waitKey(500)
            print("DONE")
            for p in points:
                print(f"{{p[0]}},{{p[1]}}")
            break
        else:
            print("至少需要3个点")
    elif key == ord('r'):
        points = []
        temp_img = img.copy()
        cv2.putText(temp_img, "点击顶点画多边形，按c完成，按r重置，按q取消", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print("RESET")
    elif key == ord('q'):
        print("CANCELLED")
        break
cv2.destroyAllWindows()
"""
    result = subprocess.run([sys.executable, '-c', drawer_script], capture_output=True, text=True)
    output = result.stdout.strip()
    
    if "DONE" in output:
        points = []
        for line in output.split('\n'):
            if ',' in line and not line.startswith('DONE') and not line.startswith('RESET'):
                try:
                    x, y = map(int, line.split(','))
                    points.append((x, y))
                except:
                    pass
        if len(points) >= 3:
            return points
    return None


# ==================== 车道线转多边形 ====================
def lane_to_polygon(start, end, lane_width=60):
    """将车道线转换为多边形区域"""
    x1, y1 = start
    x2, y2 = end
    
    dx = x2 - x1
    dy = y2 - y1
    length = math.sqrt(dx**2 + dy**2)
    
    if length == 0:
        return []
    
    ux = dx / length
    uy = dy / length
    
    vx = -uy
    vy = ux
    
    half_width = lane_width / 2
    p1 = (int(x1 + vx * half_width), int(y1 + vy * half_width))
    p2 = (int(x1 - vx * half_width), int(y1 - vy * half_width))
    p3 = (int(x2 - vx * half_width), int(y2 - vy * half_width))
    p4 = (int(x2 + vx * half_width), int(y2 + vy * half_width))
    
    return [p1, p2, p3, p4]


# ==================== SimpleTracker ====================
class SimpleTracker:
    def __init__(self, max_distance=100, max_miss=20):
        self.next_id = 1
        self.tracks = {}
        self.max_distance = max_distance
        self.max_miss = max_miss
    
    def update(self, centers, frame_num):
        track_ids = [-1] * len(centers)
        
        for i, center in enumerate(centers):
            best_id = -1
            best_dist = float('inf')
            for tid, track in self.tracks.items():
                if frame_num - track['last_frame'] > self.max_miss:
                    continue
                dist = ((center[0] - track['last_center'][0])**2 + 
                       (center[1] - track['last_center'][1])**2)**0.5
                if dist < best_dist and dist < self.max_distance:
                    best_dist = dist
                    best_id = tid
            
            if best_id != -1:
                track_ids[i] = best_id
                self.tracks[best_id]['last_center'] = center
                self.tracks[best_id]['last_frame'] = frame_num
            else:
                new_id = self.next_id
                self.next_id += 1
                track_ids[i] = new_id
                self.tracks[new_id] = {
                    'last_center': center,
                    'last_frame': frame_num
                }
        
        to_delete = [tid for tid, track in self.tracks.items() 
                    if frame_num - track['last_frame'] > self.max_miss]
        for tid in to_delete:
            del self.tracks[tid]
        
        return track_ids