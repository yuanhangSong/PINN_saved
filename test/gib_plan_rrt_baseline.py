# rrt*测试文件
# 文件: test/gib_plan_rrt_baseline.py (修改后，支持返回rrt对象)
# 文件: test/gib_plan_rrt_baseline.py (修正碰撞检测逻辑后)

# 文件: test/gib_plan_rrt_baseline.py (修正ValueError后)
# 文件: test/gib_plan_rrt_baseline.py (最终修正版)
# 文件: test/gib_plan_rrt_baseline.py (最终修正版 V2)

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import numpy as np
import trimesh
from timeit import default_timer as timer
from rrt_algorithms.search_space.search_space import SearchSpace
from rrt_algorithms.rrt.rrt_star import RRTStar
import open3d as o3d


# =================================================================
# --- 最终修正版的 MeshSearchSpace 类 ---
# =================================================================
class MeshSearchSpace(SearchSpace):
    def __init__(self, dimension_lengths, mesh_obstacle, safety_margin=0.1):
        super().__init__(dimension_lengths, O=None)
        self.mesh = mesh_obstacle
        self.safety_margin = safety_margin
        # 注意：我们不再需要 ProximityQuery 对象了

    def obstacle_free(self, point):
        """
        重写(Override)父类方法。
        通过调用 trimesh.proximity.closest_point 计算真实距离。
        """
        # trimesh.proximity.closest_point 返回 (closest_points, distances, triangle_id)
        # 我们只需要第二个返回值：distances
        _, distance, _ = trimesh.proximity.closest_point(self.mesh, [point])
        
        # 只要这个真实距离大于我们的安全边距，该点就是自由的
        return distance[0] > self.safety_margin

    def collision_free(self, start, end, r):
        """
        重写(Override)父类方法。检查一条线段是否与网格障碍物相交。
        """
        start_point = np.array(start)
        end_point = np.array(end)
        
        if not self.obstacle_free(start_point) or not self.obstacle_free(end_point):
            return False

        direction = end_point - start_point
        segment_length = np.linalg.norm(direction)

        if segment_length < 1e-6:
            return True

        is_intersecting = self.mesh.ray.intersects_any(
            ray_origins=[start_point],
            ray_directions=[direction]
        )
        
        if not is_intersecting:
            return True
            
        locations, _, _ = self.mesh.ray.intersects_location(
            ray_origins=[start_point],
            ray_directions=[direction]
        )
        
        if len(locations) > 0:
            dist_to_intersection = np.linalg.norm(locations[0] - start_point)
            return dist_to_intersection > (segment_length - 1e-5)
        
        return True
def plan_rrt_star_once(search_space, x_init, x_goal, max_samples, q=4.0, rewire_count=64):
    """
    执行一次RRT*规划任务。
    返回: (path, planning_time, rrt_object)
          如果成功，path是numpy数组。
          如果失败，path是None。
          rrt_object总是返回，包含了树的信息。
    """
    rrt = RRTStar(search_space, q, x_init, x_goal, max_samples, 1.0, 0.0, rewire_count)
    
    start_time = timer()
    path = rrt.rrt_star()
    end_time = timer()
    
    planning_time = end_time - start_time
    
    if path is not None:
        return np.array(path), planning_time, rrt
    else:
        return None, planning_time, rrt

# --- (主函数块 if __name__ == '__main__': 的内容保持不变) ---
# ...

# --- 添加一个主函数块，用于单独测试这个文件 ---
if __name__ == '__main__':
    # 这个部分只在直接运行 `python test/gib_plan_rrt_baseline.py` 时执行
    # 用于快速验证单次规划和可视化
    print("--- 单次RRT*规划测试 ---")
    gib_id = 0
    #mesh_filepath = f"datasets/gibson/{gib_id}/mesh_z_up_scaled.off"
    mesh_filepath = f"datasets/c3d02/{gib_id}/mesh_z_up_scaled.off"
    
    X_dimensions = np.array([(-15, 15), (-15, 15), (-15, 15)])
    start_goal = np.array([[-4.5, -1.5, -3, 7, 7, 2.5]]) #(-4.5, -1.5, -3), 'goal': (7, 7, 2.5)
    x_init = tuple(start_goal[0, :3])
    x_goal = tuple(start_goal[0, 3:])

    scene_mesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh.apply_scale(20)
    
    X = MeshSearchSpace(X_dimensions, scene_mesh)
    
    path, planning_time = plan_rrt_star_once(X, x_init, x_goal, max_samples=4096)
    
    print(f"规划用时: {planning_time:.4f} 秒")
    if path is not None:
        print("已找到路径！现在进行可视化...")
        # (此处省略可视化代码，和之前一样)
    else:
        print("未能找到路径。")