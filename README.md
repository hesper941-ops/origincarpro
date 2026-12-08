# OriginCar · ROS 2 智能车导航与底盘控制

面向 OriginCar 底盘和 RDK X5 的赛事智能车工程。任务状态机根据语义航点和二维码方向选择路线，跟踪节点用里程计闭环生成速度指令，视觉避障模块通过速度仲裁临时接管。启停门控统一控制底盘速度输出。

## 系统架构

```text
语义地图 + 二维码 ─→ task_manager ─→ 当前航点
当前航点 + 里程计 ─→ target_tracker ─→ 跟踪速度 ┐
YOLO 障碍检测    ─→ 避障控制器      ─→ 避障速度 ┴→ 速度仲裁 → 启停门控 → 底盘
```

| 模块 | 职责 |
| --- | --- |
| [origincar_nav](origincar_nav) | 语义航点状态机、基于位置与航向误差的跟踪、速度限幅、轨迹及地图可视化。 |
| [origincar_avoid](origincar_avoid) | 基于障碍位置与地图边界的绕行决策、跟踪和避障速度仲裁、启动与急停门控。 |
| [origincar_base](origincar_base) | 底盘串口通信、里程计与 IMU 数据接口，以及 EKF 配置。 |
| [qr_code_detection](qr_code_detection) / [vision_birdview](vision_birdview) | 在检测区域解码二维码，以及生成鸟瞰图供视觉调试。 |

Nav2 配置可用于独立调试。赛事主任务使用语义航点与里程计跟踪，可在 `/mission_state`、`/current_goal` 和 `/track_cmd_vel` 观察任务和控制输出。

## 构建与运行

使用 Ubuntu、ROS 2 Humble、colcon 和 Python 3。从仓库根目录可以单独构建并检查导航包，验证入口无需连接底盘。

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select origincar_msg origincar_nav
source install/setup.bash
ros2 launch origincar_nav competition_nav.launch.py --show-args
ros2 launch origincar_nav competition_nav.launch.py enable_visualization:=false
```

观察跟踪输出时，需要向导航节点提供里程计和任务输入。整车入口是 `ros2 launch origincar_bringup competition_bringup.launch.py`，依赖底盘、相机和板端视觉运行环境。当前仓库的 `origincar_avoid/CMakeLists.txt` 仍引用缺失的 `scripts/` 路径，控制节点源码位于 `origincar_avoid/origincar_avoid/`。整车联调前需补齐避障及门控节点的安装配置，并核对板端驱动和模型文件。

在 ROS 2 Humble 下单独启动导航节点时，已验证任务和跟踪进程可启动。使用 Ctrl+C 停止时，`task_manager` 的退出流程可能在 ROS 上下文关闭后发布消息并产生 `RCLError`。

详见 [赛事导航框架、话题与现场联调说明](docs/competition_navigation_framework.md)。
