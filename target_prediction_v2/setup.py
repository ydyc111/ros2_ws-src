from setuptools import setup
import os
from glob import glob
package_name = 'target_prediction_v2'
setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # 注册 launch 文件目录
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='smp',
    maintainer_email='smp@todo.todo',
    description='目标识别与行为预测包',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'motion_tracker_v2 = target_prediction_v2.motion_tracker_v2:main',
            'ca_predictor_v2 = target_prediction_v2.ca_predictor_v2:main',
            'prediction_debug_v2 = target_prediction_v2.prediction_debug_v2:main',
            'prediction_recorder_v2 = target_prediction_v2.prediction_recorder_v2:main',
        ],
    },
)
