import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'face_behavior_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='smp',
    maintainer_email='smp@todo.todo',
    description='Face behavior and affect trend analysis',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'face_behavior_node = face_behavior_detector.face_behavior_node:main',
            'face_behavior_node_renew = face_behavior_detector.face_behavior_node_renew:main',
            'piper_tts_node = face_behavior_detector.piper_tts_node:main',
            'voice_psych_node = face_behavior_detector.voice_psych_node:main',
            'robot_brain_node = face_behavior_detector.robot_brain_node:main', # 新增
            'dialog_monitor_node  = face_behavior_detector.dialog_monitor_node:main',   # ← 新增
            'book_agent_node = face_behavior_detector.book_agent_node:main',
            'stitch_node = face_behavior_detector.stitch_node:main',
            'book_reader_agent = face_behavior_detector.book_reader_agent:main',
            'book_dialog_node = face_behavior_detector.book_dialog_node:main',
            'book_scanner_agent = face_behavior_detector.book_scanner_agent:main',
            'voice_segment_node = face_behavior_detector.voice_segment_node:main',
            'voice_robust_asr_node = face_behavior_detector.voice_robust_asr_node:main',
            'robot_brain_robust_node = face_behavior_detector.robot_brain_robust_node:main',
            'piper_tts_robust_node = face_behavior_detector.piper_tts_robust_node:main',  # 新增
            'voice_intent_router_node = face_behavior_detector.voice_intent_router_node:main',
            'vlm_grounding_node = face_behavior_detector.vlm_grounding_node:main',
            'voice_control_router_node = face_behavior_detector.voice_control_router_node:main',
        ],
    },
)
