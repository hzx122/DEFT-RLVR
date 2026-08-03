import os
from setuptools import setup, find_packages

# Change directory to allow installation from anywhere
script_folder = os.path.dirname(os.path.realpath(__file__))
os.chdir(script_folder)

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="deft-rlvr",
    version="1.0.0",
    author="Zewei Zhou, Tianhui Cai, Seth Z. Zhao, Yun Zhang, Zhiyu Huang, Bolei Zhou, Jiaqi Ma",
    description="DEFT-RLVR: data-construction to rubric-judge RL chain",
    url="https://github.com/ucla-mobility/AutoVLA",
    packages=find_packages(where=script_folder),
    package_dir={"": "."},
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    license="Academic-Software-License",
    install_requires=requirements,
)