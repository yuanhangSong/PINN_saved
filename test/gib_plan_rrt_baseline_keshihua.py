# 可视化 不做统计！
import sys
import os

# 将当前文件的父目录(test)的父目录(P-NTFields)添加到Python的模块搜索路径中
# os.path.realpath(__file__) 获取当前文件的绝对路径
# os.path.dirname() 获取路径所在的目录
# 我们需要添加的是项目的根目录，所以是两次 os.path.dirname()
project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)
# =================================================================
# 步骤 1: 必要的库导入
# =================================================================
import numpy as np
import trimesh
import open3d as o3d
from timeit import default_timer as timer

# 从您复制过来的 rrt_algorithms 库中导入
from rrt_algorithms.search_space.search_space import SearchSpace
from rrt_algorithms.rrt.rrt_star import RRTStar


# =================================================================
# 步骤 2: 自定义的 MeshSearchSpace 类
# =================================================================
class MeshSearchSpace(SearchSpace):
    """
    一个自定义的搜索空间，专门用于处理三角网格障碍物。
    """
    def __init__(self, dimension_lengths, mesh_obstacle):
        """
        初始化函数。
        :param dimension_lengths: 搜索空间的边界，格式为 np.array([(min_x, max_x), ...])
        :param mesh_obstacle: 一个 trimesh.Trimesh 对象，代表整个场景的障碍物。
        """
        # 调用父类的__init__，但障碍物列表O设置为空，因为我们不用它的R-tree。
        super().__init__(dimension_lengths, O=None)
        
        # 保存我们的网格对象
        self.mesh = mesh_obstacle

    def obstacle_free(self, point):
        """
        重写(Override)父类方法。检查一个点是否在网格障碍物内部。
        :param point: 要检查的点 (tuple or list)
        :return: 如果点是自由的（不在障碍物内），返回True。
        """
        # trimesh.Trimesh.contains() 会返回一个布尔数组，告诉我们哪些点在网格内部。
        is_inside = self.mesh.contains([point])
        return not is_inside[0]

    def collision_free(self, start, end, r):
        """
        重写(Override)父类方法。检查一条线段是否与网格障碍物相交。
        这个实现比父类的方法高效得多。
        :param start: 线段起点 (tuple or list)
        :param end: 线段终点 (tuple or list)
        :param r: 分辨率参数 (我们在这里用不到，但为了保持函数签名一致而保留)
        :return: 如果线段是自由的（不与障碍物相交），返回True。
        """
        start_point = np.array(start)
        end_point = np.array(end)
        
        # 首先检查起点和终点自身是否在障碍物内
        if not self.obstacle_free(start_point) or not self.obstacle_free(end_point):
            return False

        direction = end_point - start_point
        segment_length = np.linalg.norm(direction)

        # 如果线段长度几乎为零，则视为无碰撞
        if segment_length < 1e-6:
            return True

        # 使用trimesh的ray.intersects_location进行射线-网格相交检测
        locations, _, _ = self.mesh.ray.intersects_location(
            ray_origins=[start_point],
            ray_directions=[direction]
        )
        
        # 如果没有碰撞点，则路径自由
        if len(locations) == 0:
            return True
            
        # 检查所有碰撞点，看是否有任何一个位于线段上
        for loc in locations:
            dist_to_intersection = np.linalg.norm(loc - start_point)
            if dist_to_intersection < segment_length:
                return False  # 发现了一个在线段上的碰撞点

        # 所有碰撞点都在线段之外
        return True

# =================================================================
# 步骤 3: 主规划逻辑
# =================================================================
if __name__ == '__main__':
    # 1. 定义搜索空间和起止点 (与你的gib_plan.py保持一致)
    gib_id = 0
    #mesh_filepath = f"datasets/gibson/{gib_id}/mesh_z_up_scaled.off"
    mesh_filepath = f"datasets/c3d02/{gib_id}/mesh_z_up_scaled.off"

    # 注意：要根据你放大20倍后的坐标来定义边界
    # 这个边界应该足够大以包含整个场景和所有可能的路径
    X_dimensions = np.array([(-15, 15), (-15, 15), (-15, 15)]) 

    start_goal = np.array([[-4.5, -1.5, -3, 7, 7, 2.5]]) #(-4.5, -1.5, -3), 'goal': (7, 7, 2.5)
    x_init = tuple(start_goal[0, :3])
    x_goal = tuple(start_goal[0, 3:])

    # 2. 加载Mesh障碍物
    scene_mesh = trimesh.load_mesh(mesh_filepath)
    scene_mesh.apply_scale(20) # 同样进行放大

    # 3. 实例化我们自定义的搜索空间
    X = MeshSearchSpace(X_dimensions, scene_mesh)

    # 4. 设置RRT*参数 (可以从 rrt-algorithms/examples/rrt_star/rrt_star_3d.py 参考)
    q = 4.0           # 步长 (可以根据场景调整)
    r = 1.0           # 碰撞检测分辨率 (在我们的新方法里没用，但需要提供)
    max_samples = 4096 # 最大采样点数 (可以适当增加以提高成功率)
    rewire_count = 64   # 重接线邻域点数
    prc = 0.0         # 连接目标的概率 (设为0，直到最后才连接)

    # 5. 创建并运行RRT*
    rrt = RRTStar(X, q, x_init, x_goal, max_samples, r, prc, rewire_count)
    print("开始RRT*规划...")
    start_time = timer()
    path = rrt.rrt_star()
    end_time = timer()
    print(f"RRT*规划用时: {end_time - start_time:.4f} 秒")

    # 6. 可视化结果 (复用你的open3d代码)
    if path is not None:
        print("已找到路径！")
        path_points = np.array(path)

        # 创建路径的点云
        lines = []
        for i in range(len(path_points) - 1):
            lines.append([i, i + 1])
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(path_points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.paint_uniform_color([1.0, 0.0, 0.0]) # 路径用红色

        # 加载场景网格
        mesh_o3d = o3d.io.read_triangle_mesh(mesh_filepath)
        mesh_o3d.scale(20, center=(0, 0, 0))
        mesh_o3d.compute_vertex_normals()
        
        # 可视化
        o3d.visualization.draw_geometries([mesh_o3d, line_set])
    else:
        print("在给定的采样次数内未能找到路径。可以尝试增加 max_samples。")