"""
车道线折线段B样条平滑处理脚本（带可视化功能）
"""

import json
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# 导入可视化库（可选）
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    print("注意: plotly未安装，交互式可视化功能不可用。安装命令: pip install plotly")


class PolylineSmoother:
    """折线段B样条平滑处理器"""
    
    def __init__(self, 
                 min_points_per_meter: float = 2.0,  # 采样密度 (每0.5m一个点)
                 max_points_per_meter: float = 10.0, # 最大密度 (每0.1m一个点)，增加以提供更强约束
                 smoothing_factor: float = 0.05,      # 适中的平滑因子
                 min_control_points: int = 4):
        """
        初始化平滑处理器
        
        Args:
            min_points_per_meter: 每米最小采样点数
            max_points_per_meter: 每米最大采样点数
            smoothing_factor: 平滑因子 (0-1)，越小越贴近原始点
            min_control_points: B样条最小控制点数
        """
        self.min_points_per_meter = min_points_per_meter
        self.max_points_per_meter = max_points_per_meter
        self.smoothing_factor = smoothing_factor
        self.min_control_points = min_control_points
        
    def calculate_polyline_length(self, points: List[Dict]) -> float:
        """计算折线段长度"""
        if len(points) < 2:
            return 0.0
        
        total_length = 0.0
        for i in range(len(points) - 1):
            p1 = np.array([points[i]['x'], points[i]['y']])
            p2 = np.array([points[i+1]['x'], points[i+1]['y']])
            total_length += np.linalg.norm(p2 - p1)
        
        return total_length
    
    def calculate_curvature_estimate(self, points: List[Dict]) -> float:
        """估算折线段曲率（用于自适应参数调整）"""
        if len(points) < 3:
            return 0.0
        
        # 提取坐标
        coords = np.array([[p['x'], p['y']] for p in points])
        
        # 计算相邻线段夹角变化
        angles = []
        for i in range(1, len(coords) - 1):
            v1 = coords[i] - coords[i-1]
            v2 = coords[i+1] - coords[i]
            
            # 计算夹角
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)
            
            if norm_v1 > 0 and norm_v2 > 0:
                cos_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
                # 防止数值误差
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)
                angles.append(angle)
        
        if angles:
            # 平均角度变化率作为曲率估计
            avg_angle = np.mean(angles)
            return avg_angle
        return 0.0

    def _point_in_polygon(self, point: Tuple[float, float], polygon: List[Tuple[float, float]]) -> bool:
        """射线法判断点是否在多边形内（含边界）"""
        x, y = point
        inside = False
        n = len(polygon)
        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n]
            # 判断射线是否与边相交
            if ((y1 > y) != (y2 > y)):
                x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x_int >= x - 1e-9:  # 包含边界，容忍微小误差
                    inside = not inside
            # 点在边上
            if abs((y - y1) * (x2 - x1) - (x - x1) * (y2 - y1)) < 1e-9:
                if min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and \
                   min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
                    return True
        return inside

    def _closest_point_on_segment(self, p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """返回点p到线段ab的最近点"""
        ab = b - a
        ab_len2 = np.dot(ab, ab)
        if ab_len2 < 1e-12:
            return a
        t = np.dot(p - a, ab) / ab_len2
        t = max(0.0, min(1.0, t))
        return a + t * ab

    def _project_to_polygon(self, point: Tuple[float, float], polygon: List[Tuple[float, float]]) -> Tuple[float, float]:
        """将点投影到多边形边界上最近点"""
        p = np.array(point)
        best = None
        best_dist2 = float('inf')
        n = len(polygon)
        for i in range(n - 1):
            a = np.array(polygon[i])
            b = np.array(polygon[i + 1])
            candidate = self._closest_point_on_segment(p, a, b)
            d2 = np.dot(p - candidate, p - candidate)
            if d2 < best_dist2:
                best_dist2 = d2
                best = candidate
        # 处理首尾闭合边
        if polygon[0] != polygon[-1]:
            a = np.array(polygon[-1])
            b = np.array(polygon[0])
            candidate = self._closest_point_on_segment(p, a, b)
            d2 = np.dot(p - candidate, p - candidate)
            if d2 < best_dist2:
                best = candidate
        return float(best[0]), float(best[1])
    
    def adaptive_smoothing_parameters(self, 
                                     length: float, 
                                     num_points: int,
                                     curvature: float) -> Dict:
        """根据折线段特征自适应确定平滑参数"""
        
        # 基础参数
        params = {
            's': None,  # 平滑参数，None表示使用B样条插值
            'k': 2,     # B样条阶数（2次以增加约束）
            'n_samples': None  # 采样点数
        }
        
        # 1. 确定采样点数（基于长度和曲率）
        # 基本采样密度
        base_density = self.min_points_per_meter
        
        # 曲率影响：高曲率需要更多采样点
        curvature_factor = 1.0 + curvature * 3.0  # 增加因子以提供更强约束
        
        # 计算目标采样点数
        target_points = int(length * base_density * curvature_factor)
        target_points = max(target_points, 
                          min(num_points * 2,  # 至少原始点数的2倍
                              int(length * self.max_points_per_meter)))
        
        # 确保采样点数合理
        # 移除过小的上限(50)，防止长距离线段采样不足导致锯齿
        # 设置一个较大的上限(如1000)以防止过大
        target_points = max(10, min(target_points, 1000))
        params['n_samples'] = target_points
        
        # 2. 确定平滑参数s
        # s值控制平滑程度。s越大越平滑，s=0为插值。
        # s的物理意义约为：(m * v)^2，其中m是点数，v是平均允许误差
        
        # 基础平滑参数计算
        # 假设允许的平均误差为 0.2m ~ 0.5m，取决于 smoothing_factor
        # smoothing_factor 0.1 -> 误差约 0.1m
        # smoothing_factor 0.5 -> 误差约 0.3m
        
        base_error = 0.1 + (self.smoothing_factor * 0.4)  # 0.1m ~ 0.5m
        
        # 对于高曲率线段（可能是尖点噪声），增加平滑力度
        if curvature > 0.5:
            # 如果曲率很大，可能是噪声，给予更大的容忍度
            base_error *= 1.5
        
        # 计算s值: s = m * (error^2)
        params['s'] = num_points * (base_error ** 2)
        
        # 对于极短线段，稍微减小s以保持形状，但不能太小以免保留尖点
        if length < 5.0:
            params['s'] *= 0.5
            
        # 确保s不为0（除非点数太少只能插值）
        if num_points < self.min_control_points:
             params['s'] = 0

        
        # 3. 确定B样条阶数
        if num_points < 4:
            params['k'] = min(2, num_points - 1)  # 降阶
        else:
            params['k'] = 2  # 使用2次B样条以增加约束，减少过度平滑
        
        return params
    
    def _calculate_signed_area(self, points: List[Dict]) -> float:
        """计算多边形有向面积，用于判断时针方向"""
        area = 0.0
        for i in range(len(points)):
            j = (i + 1) % len(points)
            area += points[i]['x'] * points[j]['y']
            area -= points[j]['x'] * points[i]['y']
        return 0.5 * area

    def _is_convex_corner(self, p_prev, p_curr, p_next, is_ccw: bool) -> bool:
        """判断拐角是否为凸角（对于闭合多边形内部而言）"""
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        
        # 叉积 z分量
        cross_product = v1[0] * v2[1] - v1[1] * v2[0]
        
        # 如果是逆时针(CCW, Area>0)，凸角意味着左转，Cross > 0
        # 如果是顺时针(CW, Area<0)，凸角意味着右转，Cross < 0
        if is_ccw:
            return cross_product > -1e-6 # 容忍微小误差
        else:
            return cross_product < 1e-6

    def _smart_corner_smoothing(self, points: List[Dict]) -> List[Dict]:
        """
        智能拐角平滑：
        - 凸角：内切圆角（保持在多边形内侧）。
        - 凹角：外包络（控制点向多边形内部推），并进行多边形内判定，若越界则回退为原始角点。
        """
        if len(points) < 3:
            return points
            
        # 检查是否闭合
        is_closed = False
        p_start = np.array([points[0]['x'], points[0]['y']])
        p_end = np.array([points[-1]['x'], points[-1]['y']])
        if np.linalg.norm(p_start - p_end) < 1e-3:
            is_closed = True
            
        # 计算方向
        is_ccw = True
        if is_closed:
            area = self._calculate_signed_area(points)
            is_ccw = area > 0

        # 构建闭合多边形用于内外判断
        poly_coords = [(p['x'], p['y']) for p in points]
        if poly_coords[0] != poly_coords[-1]:
            poly_coords.append(poly_coords[0])

        new_points = [points[0]]
        
        for i in range(1, len(points) - 1):
            p_prev = np.array([points[i-1]['x'], points[i-1]['y']])
            p_curr = np.array([points[i]['x'], points[i]['y']])
            p_next = np.array([points[i+1]['x'], points[i+1]['y']])
            
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            
            l1 = np.linalg.norm(v1)
            l2 = np.linalg.norm(v2)
            
            if l1 < 1e-3 or l2 < 1e-3:
                new_points.append(points[i])
                continue
                
            # 判断凸凹性
            is_convex = True
            if is_closed:
                is_convex = self._is_convex_corner(p_prev, p_curr, p_next, is_ccw)
            
            # 计算夹角余弦
            u1 = v1 / l1
            u2 = v2 / l2
            cos_angle = np.dot(u1, u2)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            
            # 阈值：cos_angle < cos(120°) ≈ -0.5 (约120度) 进行处理
            if cos_angle < -0.5:
                # 计算角度
                angle = np.arccos(cos_angle)
                
                # 确定切线长度
                base_cut_dist = min(l1 * 0.25, l2 * 0.25, 2.0)
                
                if is_convex:
                    # 凸角：降低平滑因子，保留尖角轮廓（减少切线长度）
                    cut_dist = base_cut_dist * 0.3  # 进一步减少以更精准内切
                    num_steps = max(15, int(angle * 30))  # 进一步增加采样点避免切角
                else:
                    # 凹角：提高平滑因子，更顺滑切过（增加切线长度）
                    cut_dist = base_cut_dist * 1.5
                    num_steps = max(20, int(angle * 50))  # 进一步增加采样点更平滑
                
                p_start = p_curr - u1 * cut_dist
                p_end = p_curr + u2 * cut_dist
                
                if is_convex:
                    # 左转（路面凸角）：内切圆角处理
                    # 使用角点作为控制点，生成的贝塞尔曲线在三角形内部（即多边形内部）
                    # 效果：切掉一点路面，使转弯圆滑
                    p_control = p_curr
                else:
                    # 右转（障碍物凸角）：外包络处理
                    # 必须绕过角点，不能切进去（否则会撞到障碍物）
                    # 计算外推控制点，使贝塞尔曲线经过原角点 p_curr
                    # 效果：曲线向路面内侧鼓出，包住障碍物角点
                    p_mid = (p_start + p_end) / 2.0
                    p_control = 2 * p_curr - p_mid

                # 生成贝塞尔曲线点
                for k in range(num_steps + 1):
                    t = k / num_steps
                    p_bezier = (1-t)**2 * p_start + 2*t*(1-t) * p_control + t**2 * p_end
                    new_points.append({
                        'x': float(p_bezier[0]),
                        'y': float(p_bezier[1]),
                        'z': points[i].get('z', 0)
                    })
                    # 确保角点被包含：在中间插入原始角点
                    if k == num_steps // 2:
                        new_points.append({
                            'x': points[i]['x'],
                            'y': points[i]['y'],
                            'z': points[i].get('z', 0)
                        })
            else:
                new_points.append(points[i])
                
        new_points.append(points[-1])
        return new_points

    def _densify_points(self, points: List[Dict], interval: float = 0.5) -> List[Dict]:
        """
        对折线段进行线性插值加密，确保每隔interval米有一个点
        在折角附近（夹角<120度）加密采样，interval减半
        """
        if len(points) < 2:
            return points
            
        densified = [points[0]]
        
        for i in range(len(points) - 1):
            p1 = np.array([points[i]['x'], points[i]['y']])
            p2 = np.array([points[i+1]['x'], points[i+1]['y']])
            
            dist = np.linalg.norm(p2 - p1)
            
            # 检查是否为折角（需要前后点）
            is_corner = False
            if i > 0 and i < len(points) - 1:
                p_prev = np.array([points[i-1]['x'], points[i-1]['y']])
                p_curr = p1
                p_next = p2
                v1 = p_curr - p_prev
                v2 = p_next - p_curr
                l1 = np.linalg.norm(v1)
                l2 = np.linalg.norm(v2)
                if l1 > 0 and l2 > 0:
                    cos_angle = np.dot(v1, v2) / (l1 * l2)
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                    if cos_angle < -0.5:  # 约120度
                        is_corner = True
            
            # 根据是否折角调整interval
            local_interval = interval * 0.5 if is_corner else interval
            
            if dist > local_interval:
                # 需要插入点
                num_segments = int(np.ceil(dist / local_interval))
                for j in range(1, num_segments):
                    t = j / num_segments
                    p_new = p1 + t * (p2 - p1)
                    densified.append({
                        'x': float(p_new[0]),
                        'y': float(p_new[1]),
                        'z': 0.0
                    })
            
            densified.append(points[i+1])
            
        return densified

    def apply_b_spline_smoothing(self, 
                                points: List[Dict], 
                                params: Dict,
                                boundary_points: Optional[List[Dict]] = None) -> List[Dict]:
        """应用B样条平滑"""
        
        if len(points) < 2:
            return points  # 无法平滑
        
        # 预处理1：去除重复点
        unique_points = [points[0]]
        for i in range(1, len(points)):
            p1 = np.array([points[i]['x'], points[i]['y']])
            p2 = np.array([unique_points[-1]['x'], unique_points[-1]['y']])
            if np.linalg.norm(p1 - p2) > 1e-3:  # 距离大于1mm
                unique_points.append(points[i])
        
        if len(unique_points) < 2:
            return points
            
        # 预处理2：智能拐角平滑 (凸角内切，凹角外包络)
        rounded_points = self._smart_corner_smoothing(unique_points)

        # 预处理3：线性插值加密 (关键步骤：增加控制点以限制B样条的自由度)
        # 使用更小的间隔（0.2m）来确保形状被保留，同时提供足够的点进行平滑
        densified_points = self._densify_points(rounded_points, interval=0.2)
        
        # 提取坐标
        x = [p['x'] for p in densified_points]
        y = [p['y'] for p in densified_points]

        # 构建闭合多边形用于边界检测
        polygon_coords = [(p['x'], p['y']) for p in unique_points]
        if polygon_coords[0] != polygon_coords[-1]:
            polygon_coords.append(polygon_coords[0])
        
        # 转换为numpy数组
        points_array = np.column_stack([x, y])
        
        try:
            # 参数化：使用累积弦长参数化
            t = np.zeros(len(points_array))
            for i in range(1, len(points_array)):
                dist = np.linalg.norm(points_array[i] - points_array[i-1])
                t[i] = t[i-1] + dist
            
            # 防止除以零
            if t[-1] == 0:
                return points
                
            t = t / t[-1]  # 归一化到[0,1]
            
            # 检查点数是否足够进行指定阶数的B样条
            k = params['k']
            if len(densified_points) <= k:
                k = len(densified_points) - 1
            
            if k < 1:
                return points
            
            # 重新计算s值
            # 目标：严格贴合预处理后的路径，防止越界
            # 既然我们已经在预处理阶段生成了安全的外包络几何形状，
            # B样条的任务就是精确描绘这个形状，而不是去"平滑"它（引入误差）。
            # 因此，我们将误差容忍度设为极小值，强制B样条穿过控制点。
            
            # 基础误差设为 1mm (0.001m)，几乎等于插值
            base_error = 0.001
            
            # s = m * (error^2)
            s_val = len(densified_points) * (base_error ** 2)
            
            # 计算B样条
            tck, u = splprep([x, y], 
                             k=k, 
                             s=s_val, 
                             per=False)
            
            # 在新的参数点上采样
            n_samples = params['n_samples']
            u_new = np.linspace(0, 1, n_samples)
            
            # 计算平滑后的点
            smoothed = splev(u_new, tck)
            
            # 创建新的点列表
            smoothed_points = []
            for i in range(len(smoothed[0])):
                smoothed_points.append({
                    'x': float(smoothed[0][i]),
                    'y': float(smoothed[1][i]),
                    'z': 0.0  # z坐标设为0，或可插值
                })
            
            # 边界约束检查：防止平滑曲线越过out_of_range边界
            if boundary_points:
                # 构建闭合多边形（假设out_of_range形成边界环）
                boundary_polygon = [(p['x'], p['y']) for p in boundary_points]
                if boundary_polygon and boundary_polygon[0] != boundary_polygon[-1]:
                    boundary_polygon.append(boundary_polygon[0])
                
                for point in smoothed_points:
                    point_tuple = (point['x'], point['y'])
                    if not self._point_in_polygon(point_tuple, boundary_polygon):
                        # 点在多边形外，投影到边界上
                        projected = self._project_to_polygon(point_tuple, boundary_polygon)
                        point['x'] = projected[0]
                        point['y'] = projected[1]
            
            return smoothed_points
                
        except Exception as e:
            print(f"B样条平滑失败: {e}")
            return points  # 失败时返回原始点
    
    def smooth_polyline(self, polyline: List[Dict], boundary_points: Optional[List[Dict]] = None) -> List[Dict]:
        """平滑单个折线段"""
        
        if len(polyline) < 3:
            # 对于只有2个点的线段，直接返回（或简单插值）
            if len(polyline) == 2:
                # 可选：在两点间插值增加点数
                p1 = np.array([polyline[0]['x'], polyline[0]['y']])
                p2 = np.array([polyline[1]['x'], polyline[1]['y']])
                length = np.linalg.norm(p2 - p1)
                
                if length > 3.0:  # 如果线段较长，增加插值点
                    n_interp = max(3, int(length * self.min_points_per_meter))
                    t = np.linspace(0, 1, n_interp)
                    
                    smoothed = []
                    for ti in t:
                        point = p1 + ti * (p2 - p1)
                        smoothed.append({
                            'x': float(point[0]),
                            'y': float(point[1]),
                            'z': 0.0
                        })
                    return smoothed
            return polyline
        
        # 计算线段特征
        length = self.calculate_polyline_length(polyline)
        curvature = self.calculate_curvature_estimate(polyline)
        
        # 获取自适应参数
        params = self.adaptive_smoothing_parameters(
            length=length,
            num_points=len(polyline),
            curvature=curvature
        )
        
        # 应用B样条平滑
        smoothed_points = self.apply_b_spline_smoothing(polyline, params, boundary_points)
        
        return smoothed_points


class AnnotationVisualizer:
    """标注数据可视化器"""
    
    def __init__(self):
        """初始化可视化器"""
        if not HAS_PLOTLY:
            raise ImportError("需要安装plotly: pip install plotly")
        
        # 定义颜色映射 (原始颜色, 平滑后颜色)
        # 使用高对比度的霓虹色系，适合深色背景
        # 增强原始线段的可见性，移除透明度，使用更亮的颜色
        self.color_map = {
            'road_boundary': ('#E0FFFF', '#00BFFF'),  # 原始:浅青 -> 平滑:深天蓝
            'obstacle_boundary': ('#FFB6C1', '#FF1493'), # 原始:浅粉 -> 平滑:深粉红
            'out_of_range': ('#DCDCDC', '#808080'),    # 原始:亮灰 -> 平滑:灰
            'default': ('#98FB98', '#32CD32')          # 原始:苍白绿 -> 平滑:酸橙绿
        }

    def plot_interactive_comparison(self, 
                                   original_sample: List[Dict], 
                                   smoothed_sample: List[Dict],
                                   sample_id: str,
                                   save_path: Optional[str] = None):
        """
        使用Plotly绘制交互式对比图 (美化版)
        """
        if not HAS_PLOTLY:
            print("Plotly未安装，跳过交互式绘图")
            return

        fig = go.Figure()

        # 1. 绘制原始数据 (作为底层参考)
        for i, polyline in enumerate(original_sample):
            cls = polyline.get('attribute_tokens', {}).get('Class', 'default')
            color_original, _ = self.color_map.get(cls, self.color_map['default'])
            
            points = polyline['polyine']
            xs = [p['x'] for p in points]
            ys = [p['y'] for p in points]
            
            # 添加原始线
            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                mode='markers+lines',
                name=f'原始-{cls}',
                line=dict(color=color_original, width=1.5, dash='dot'), # 增加宽度，保持虚线
                marker=dict(size=5, symbol='circle-open', color=color_original, line=dict(width=1.5)), # 增大点，加粗边框
                opacity=0.9, # 显著提高不透明度
                legendgroup='original',
                showlegend=(i==0), # 只显示第一个图例，避免重复
                hoverinfo='name+x+y'
            ))

        # 2. 绘制平滑后数据 (作为上层主体)
        for i, polyline in enumerate(smoothed_sample):
            cls = polyline.get('attribute_tokens', {}).get('Class', 'default')
            _, color_smoothed = self.color_map.get(cls, self.color_map['default'])
            
            points = polyline['polyine']
            xs = [p['x'] for p in points]
            ys = [p['y'] for p in points]
            
            # 添加平滑线
            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                mode='lines+markers', 
                name=f'平滑-{cls}',
                line=dict(color=color_smoothed, width=3), # 实线，粗
                # 采样点使用高亮绿色，尺寸适中，突出显示
                marker=dict(color='#00FF00', size=5, symbol='circle'), 
                opacity=1.0,
                legendgroup='smoothed',
                showlegend=(i==0),
                hoverinfo='name+x+y'
            ))

        # 3. 配置高大上的布局
        fig.update_layout(
            template='plotly_dark', # 深色主题
            title={
                'text': f'<b>路沿平滑效果</b>',
                'y':0.95,
                'x':0.5,
                'xanchor': 'center',
                'yanchor': 'top',
                'font': dict(size=24, color='#FFFFFF')
            },
            xaxis=dict(
                title='X 坐标 (m)',
                showgrid=True,
                gridcolor='rgba(128, 128, 128, 0.2)',
                zeroline=False
            ),
            yaxis=dict(
                title='Y 坐标 (m)',
                scaleanchor="x", 
                scaleratio=1,
                showgrid=True,
                gridcolor='rgba(128, 128, 128, 0.2)',
                zeroline=False
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(size=12),
                bgcolor="rgba(0,0,0,0)"
            ),
            hovermode='closest',
            dragmode='pan',
            width=2560, # 增加长度 (水平方向)
            height=1000, # 减小宽度 (垂直方向)
            margin=dict(l=50, r=50, t=80, b=50),
            
            # 添加交互按钮
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    buttons=list([
                        dict(
                            args=[{"visible": [True, True] * len(original_sample)}], # 简单估算，全部显示
                            label="全部显示",
                            method="restyle"
                        ),
                        dict(
                            args=[{"visible": "legendonly"}], # 仅显示图例选中的
                            label="重置视图",
                            method="restyle"
                        )
                    ]),
                    pad={"r": 10, "t": 10},
                    showactive=True,
                    x=0.05,
                    xanchor="left",
                    y=1.15,
                    yanchor="top"
                ),
            ]
        )

        if save_path:
            # 启用滚轮缩放
            config = {
                'scrollZoom': True, 
                'displayModeBar': True,
                'modeBarButtons/add': ['drawline', 'drawopenpath', 'eraseshape'], # 添加绘图工具
                'displaylogo': False
            }
            fig.write_html(save_path, config=config)
            print(f"交互式对比图已保存至: {save_path}")


class AnnotationProcessor:
    """JSON标注数据处理处理器"""
    
    def __init__(self, smoother_config: Dict = None, enable_visualization: bool = True):
        """初始化处理器"""
        if smoother_config is None:
            smoother_config = {}
        
        self.smoother = PolylineSmoother(**smoother_config)
        self.enable_visualization = enable_visualization and HAS_PLOTLY
        
        if self.enable_visualization:
            self.visualizer = AnnotationVisualizer()
        
        self.stats = {
            'total_samples': 0,
            'total_polylines': 0,
            'smoothed_polylines': 0,
            'length_before': [],
            'length_after': [],
            'points_before': [],
            'points_after': [],
            'class_distribution': {}
        }
    
    def load_annotations(self, file_path: str) -> Dict:
        """加载标注JSON文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    
    def save_annotations(self, data: Dict, file_path: str):
        """保存处理后的标注JSON文件"""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def process_annotations(self, annotations: Dict, 
                           visualize_samples: Optional[List[str]] = None,
                           output_dir: Optional[str] = None) -> Dict:
        """
        处理所有标注数据
        
        Args:
            annotations: 原始标注数据
            visualize_samples: 需要可视化的样本ID列表，如果为None则可视化所有样本
            output_dir: 可视化图像输出目录
            
        Returns:
            处理后的标注数据
        """
        
        processed_annotations = {}
        has_opened_browser = False
        
        for sample_key, polylines in annotations.items():
            processed_annotations[sample_key] = []
            self.stats['total_samples'] += 1
            
            # 处理当前样本的所有折线段
            sample_original = []
            sample_smoothed = []
            
            for polyline in polylines:
                self.stats['total_polylines'] += 1
                
                # 记录原始信息
                original_points = polyline['polyine']
                self.stats['points_before'].append(len(original_points))
                original_length = self.smoother.calculate_polyline_length(original_points)
                self.stats['length_before'].append(original_length)
                
                # 统计类别分布
                cls = polyline.get('attribute_tokens', {}).get('Class', 'unknown')
                self.stats['class_distribution'][cls] = self.stats['class_distribution'].get(cls, 0) + 1
                
                # 平滑处理
                smoothed_points = self.smoother.smooth_polyline(original_points)
                
                # 记录处理后信息
                self.stats['points_after'].append(len(smoothed_points))
                smoothed_length = self.smoother.calculate_polyline_length(smoothed_points)
                self.stats['length_after'].append(smoothed_length)
                
                if len(smoothed_points) != len(original_points):
                    self.stats['smoothed_polylines'] += 1
                
                # 创建新的折线段对象（保持其他属性不变）
                smoothed_polyline = polyline.copy()
                smoothed_polyline['polyine'] = smoothed_points
                
                # 添加平滑标记（可选）
                smoothed_polyline['smoothed'] = True
                
                # 保存到处理后的样本
                processed_annotations[sample_key].append(smoothed_polyline)
                
                # 保存用于可视化
                sample_original.append(polyline)
                sample_smoothed.append(smoothed_polyline)
            
            # 可视化当前样本
            if self.enable_visualization:
                # 默认只可视化第一个样本，或者用户指定的样本
                is_first_sample = (self.stats['total_samples'] == 1)
                
                should_visualize = False
                if visualize_samples is not None and len(visualize_samples) > 0:
                    # 如果用户指定了样本ID，则只可视化指定的
                    if sample_key in visualize_samples:
                        should_visualize = True
                elif is_first_sample:
                    # 否则只可视化第一个
                    should_visualize = True
                
                if should_visualize:
                    try:
                        print(f"正在生成样本 {sample_key} 的可视化图表...")
                        # 创建对比图
                        if output_dir:
                            import os
                            os.makedirs(output_dir, exist_ok=True)
                            interactive_path = f"{output_dir}/sample_{sample_key}_interactive.html"
                        else:
                            interactive_path = None
                        
                        # 3. 交互式对比图 (HTML)
                        if HAS_PLOTLY:
                            self.visualizer.plot_interactive_comparison(
                                sample_original, sample_smoothed, sample_key,
                                save_path=interactive_path
                            )
                            
                            # 自动打开第一个生成的交互式图表
                            if interactive_path and not has_opened_browser:
                                try:
                                    import webbrowser
                                    import os
                                    abs_path = os.path.abspath(interactive_path)
                                    webbrowser.open(f'file://{abs_path}')
                                    print(f"已自动打开交互式图表: {interactive_path}")
                                    has_opened_browser = True
                                except Exception as e:
                                    print(f"无法自动打开浏览器: {e}")
                        
                    except Exception as e:
                        print(f"可视化样本 {sample_key} 时出错: {e}")
        
        return processed_annotations
    
    def print_statistics(self):
        """打印处理统计信息"""
        print("=" * 60)
        print("平滑处理统计信息")
        print("=" * 60)
        print(f"总样本数: {self.stats['total_samples']}")
        print(f"总折线段数: {self.stats['total_polylines']}")
        print(f"平滑处理的折线段数: {self.stats['smoothed_polylines']}")
        
        # 类别分布
        print("\n类别分布:")
        for cls, count in self.stats['class_distribution'].items():
            percentage = (count / self.stats['total_polylines']) * 100
            print(f"  {cls}: {count} ({percentage:.1f}%)")
        
        if self.stats['points_before']:
            avg_points_before = np.mean(self.stats['points_before'])
            avg_points_after = np.mean(self.stats['points_after'])
            points_change = ((avg_points_after - avg_points_before) / avg_points_before) * 100
            print(f"\n平均点数变化: {avg_points_before:.1f} → {avg_points_after:.1f} ({points_change:+.1f}%)")
            
            avg_length_before = np.mean(self.stats['length_before'])
            avg_length_after = np.mean(self.stats['length_after'])
            length_change = ((avg_length_after - avg_length_before) / avg_length_before) * 100
            print(f"平均长度变化: {avg_length_before:.2f}m → {avg_length_after:.2f}m ({length_change:+.2f}%)")
        
        print("=" * 60)


def main():
    """主函数：命令行接口"""
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description='车道线折线段B样条平滑处理（带可视化）')
    parser.add_argument('input_file', help='输入JSON文件路径')
    parser.add_argument('output_file', help='输出JSON文件路径')
    parser.add_argument('--output_dir', default='./visualizations', 
                       help='可视化图像输出目录 (默认: ./visualizations)')
    parser.add_argument('--visualize_samples', nargs='+', default=None,
                       help='需要可视化的样本ID列表 (默认: 所有样本)')
    parser.add_argument('--min_pts_per_m', type=float, default=2.0, 
                       help='每米最小采样点数 (默认: 2.0)')
    parser.add_argument('--max_pts_per_m', type=float, default=5.0,
                       help='每米最大采样点数 (默认: 5.0)')
    parser.add_argument('--smoothing_factor', type=float, default=0.05,
                       help='平滑因子 (0-1, 默认: 0.05)')
    parser.add_argument('--min_control_pts', type=int, default=4,
                       help='B样条最小控制点数 (默认: 4)')
    parser.add_argument('--no_visualize', action='store_true',
                       help='禁用可视化')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.input_file):
        print(f"错误: 输入文件不存在: {args.input_file}")
        return
    
    # 创建输出目录（如果需要）
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 创建可视化输出目录
    if not args.no_visualize:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # 配置平滑器
    smoother_config = {
        'min_points_per_meter': args.min_pts_per_m,
        'max_points_per_meter': args.max_pts_per_m,
        'smoothing_factor': args.smoothing_factor,
        'min_control_points': args.min_control_pts
    }
    
    # 创建处理器
    processor = AnnotationProcessor(
        smoother_config=smoother_config,
        enable_visualization=not args.no_visualize
    )
    
    try:
        # 1. 加载数据
        print(f"加载数据: {args.input_file}")
        annotations = processor.load_annotations(args.input_file)
        
        # 2. 处理数据
        print("开始平滑处理...")
        smoothed_annotations = processor.process_annotations(
            annotations, 
            visualize_samples=args.visualize_samples,
            output_dir=args.output_dir if not args.no_visualize else None
        )
        
        # 3. 保存结果
        print(f"保存结果: {args.output_file}")
        processor.save_annotations(smoothed_annotations, args.output_file)
        
        # 4. 打印统计信息
        processor.print_statistics()
        
        print("\n处理完成!")
        if not args.no_visualize:
            print(f"可视化图像已保存至: {args.output_dir}")
        
    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


def interactive_example():
    """交互式使用示例"""
    import os
    print("车道线折线段平滑处理 - 交互式示例")
    print("=" * 50)
    
    # 检查plotly
    if not HAS_PLOTLY:
        print("注意: plotly未安装，可视化功能不可用。")
        print("安装命令: pip install plotly")
        return
    
    # 创建示例数据（如果文件不存在）
    if not os.path.exists('example_annotations.json'):
        print("创建示例数据...")
        create_example_data()
    
    # 配置处理器
    smoother_config = {
        'min_points_per_meter': 2.0,
        'max_points_per_meter': 6.0,
        'smoothing_factor': 0.3,
        'min_control_points': 3
    }
    
    # 创建处理器
    processor = AnnotationProcessor(smoother_config)
    
    # 加载数据
    print("加载示例数据...")
    annotations = processor.load_annotations('example_annotations.json')
    
    # 处理数据（只可视化前3个样本）
    print("处理数据并可视化...")
    sample_keys = list(annotations.keys())[:3]  # 只可视化前3个样本
    smoothed = processor.process_annotations(
        annotations, 
        visualize_samples=sample_keys,
        output_dir='./example_visualizations'
    )
    
    # 保存结果
    processor.save_annotations(smoothed, 'example_smoothed.json')
    
    # 打印统计
    processor.print_statistics()
    
    print("\n示例完成!")
    print("生成的文件:")
    print("  - example_annotations.json (原始示例数据)")
    print("  - example_smoothed.json (平滑后数据)")
    print("  - ./example_visualizations/ (可视化图像)")
    

def create_example_data():
    """创建示例数据用于演示"""
    example_data = {
        "0": [
            {
                "token": "example_0_1",
                "sample_token": 0,
                "instance_token": "instance_example_1",
                "visibility_token": "",
                "attribute_tokens": {
                    "Class": "road_boundary"
                },
                "polyine": [
                    {"x": 0, "y": 0, "z": 0},
                    {"x": 5, "y": 1, "z": 0},
                    {"x": 10, "y": 0.5, "z": 0},
                    {"x": 15, "y": 2, "z": 0},
                    {"x": 20, "y": 0, "z": 0}
                ],
                "prev": "",
                "next": "",
                "num_lidar_pts": 0,
                "num_radar_pts": 0
            },
            {
                "token": "example_0_2",
                "sample_token": 0,
                "instance_token": "instance_example_2",
                "visibility_token": "",
                "attribute_tokens": {
                    "Class": "obstacle_boundary"
                },
                "polyine": [
                    {"x": 2, "y": -2, "z": 0},
                    {"x": 8, "y": -3, "z": 0},
                    {"x": 14, "y": -2.5, "z": 0},
                    {"x": 18, "y": -3, "z": 0}
                ],
                "prev": "",
                "next": "",
                "num_lidar_pts": 0,
                "num_radar_pts": 0
            }
        ],
        "1": [
            {
                "token": "example_1_1",
                "sample_token": 1,
                "instance_token": "instance_example_3",
                "visibility_token": "",
                "attribute_tokens": {
                    "Class": "road_boundary"
                },
                "polyine": [
                    {"x": -5, "y": 5, "z": 0},
                    {"x": 0, "y": 3, "z": 0},
                    {"x": 5, "y": 6, "z": 0},
                    {"x": 10, "y": 4, "z": 0},
                    {"x": 15, "y": 7, "z": 0},
                    {"x": 20, "y": 5, "z": 0}
                ],
                "prev": "",
                "next": "",
                "num_lidar_pts": 0,
                "num_radar_pts": 0
            }
        ]
    }
    
    with open('example_annotations.json', 'w') as f:
        json.dump(example_data, f, indent=2)
    
    print("示例数据已创建: example_annotations.json")


if __name__ == "__main__":
    # 如果直接运行，使用命令行接口
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--example':
            interactive_example()
        else:
            main()
    else:
        # 如果没有命令行参数，显示帮助信息或运行示例
        print("车道线折线段B样条平滑处理器（带可视化）")
        print("=" * 50)
        print("使用方法:")
        print("  python smooth_visualize.py input.json output.json [options]")
        print("\n主要功能:")
        print("  1. B样条平滑折线段")
        print("  2. 交互式对比可视化 (HTML)")
        print("  3. 统计信息输出")
        print("\n示例:")
        print("  python smooth_visualize.py annotations.json smoothed.json")
        print("  python smooth_visualize.py annotations.json smoothed.json --visualize_samples 0 1 2")
        print("  python smooth_visualize.py annotations.json smoothed.json --no_visualize")
        print("\n运行交互式示例:")
        print("  python smooth_visualize.py --example")