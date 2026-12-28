"""Setup script for LineamentLearning v3 (delegates cleanly to pyproject.toml / src layout)."""

from setuptools import setup, find_packages
from pathlib import Path

readme = Path(__file__).parent / "README.md"
long_description = readme.read_text(encoding="utf-8") if readme.is_file() else ""

setup(
    name="lineament-learning",
    version="3.0.0",
    author="Amin Aghaee & Richard Scott",
    description="PyTorch Deep Learning & Structural Geophysics for Lineament Detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/RichardScottOZ/Lineament-Learning",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "torch>=2.1.0",
        "scikit-learn>=1.2.0",
        "pillow>=9.5.0",
        "matplotlib>=3.7.0",
        "shapely>=2.0.0",
    ],
    entry_points={
        "console_scripts": [
            "lineament-learning=lineament_learning.cli:main",
            "lineament-train=lineament_learning.cli:main_train",
            "lineament-predict=lineament_learning.cli:main_predict",
        ],
    },
)
