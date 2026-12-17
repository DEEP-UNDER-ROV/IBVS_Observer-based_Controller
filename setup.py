import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'ibvs'

launch_files = [
    (os.path.join('share', package_name, os.path.dirname(path)),[path])
    for path in glob('launch/**/*', recursive=True)
    if os.path.isfile(path)
]

config_files = [
    (os.path.join('share', package_name, 'config'), glob('config/*.yaml'))
]

setup(
    name=package_name,
    version='2.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (os.path.join('share', package_name), ['package.xml']), *launch_files, *config_files,
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SCHW4RZELISTE',
    maintainer_email='matthew.troy271@gmail.com',
    description='Stereo-enhanced IBVS Control with UKF Estimator for U-ROV',
    license='MIT',
    entry_points={
        'console_scripts': [
            'visualize = ibvs.visualisation:main',
            'ibvs1 = ibvs.ibvs1:main',
            'ibvs2 = ibvs.ibvs2:main',
            'rc_trim = ibvs.rc_trim:main',
            'rc_sign_test = ibvs.rc_sign_test_main:main',
        ],
    },
)
