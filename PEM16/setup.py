"""Offline binary packaging for Windows x64; run build_torch.cmd first."""
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class WindowsCUDAWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", "win_amd64"


if not Path("wishtrain/_wish_cuda.dll").is_file():
    raise RuntimeError("Run build_torch.cmd before packaging")

setup(
    name="wishtrain", version="0.1.0",
    description="WishTrain native BF16 CUDA optimizers for PyTorch (SM 86, CUDA 13.0)",
    python_requires=">=3.10", install_requires=["torch>=2.11"],
    packages=["wishtrain"], package_data={"wishtrain": ["_wish_cuda.dll"]},
    cmdclass={"bdist_wheel": WindowsCUDAWheel},
)
