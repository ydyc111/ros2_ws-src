from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
def generate_launch_description():
    model_path = LaunchConfiguration('model_path')
    target_class_id = LaunchConfiguration('target_class_id')
    T_LEAD = LaunchConfiguration('T_LEAD')
    Q_BASE = LaunchConfiguration('Q_BASE')
    R_BASE = LaunchConfiguration('R_BASE')
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value='/home/smp/models/yolov8n.onnx'),
        DeclareLaunchArgument('target_class_id', default_value='-1'),
        DeclareLaunchArgument('T_LEAD', default_value='1.0'),
        DeclareLaunchArgument('Q_BASE', default_value='80.0'),
        DeclareLaunchArgument('R_BASE', default_value='12.0'),
        Node(
            package='target_prediction_v2',
            executable='motion_tracker_v2',
            name='motion_tracker_v2',
            output='screen',
            parameters=[{
                'model_path': model_path,
                'target_class_id': target_class_id,
                'conf_threshold': 0.35,
                'detect_interval': 6,
                'tracker_type': 'CSRT',
            }]
        ),
        Node(
            package='target_prediction_v2',
            executable='ca_predictor_v2',
            name='ca_predictor_v2',
            output='screen',
            parameters=[{
                'T_LEAD': T_LEAD,
                'Q_BASE': Q_BASE,
                'R_BASE': R_BASE,
            }]
        ),
        Node(
            package='target_prediction_v2',
            executable='prediction_debug_v2',
            name='prediction_debug_v2',
            output='screen',
        ),
        Node(
            package='target_prediction_v2',
            executable='prediction_recorder_v2',
            name='prediction_recorder_v2',
            output='screen',
            parameters=[{'output_dir': '/home/smp/prediction_logs'}]
        ),
    ])
