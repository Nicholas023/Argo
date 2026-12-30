"""Offline binary packaging for Linux and Windows x64; build the CUDA library first."""
from pathlib import Path
import sys
import sysconfig

from setuptools import setup
try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # Ubuntu ships older setuptools with bdist_wheel in wheel.
    from wheel.bdist_wheel import bdist_wheel


if sys.platform == "win32":
    LIBRARY = "_wish_cuda.dll"
elif sys.platform.startswith("linux"):
    LIBRARY = "_wish_cuda.so"
else:
    raise RuntimeError("wishtrain binary wheels support Linux and Windows x64 only")


class PlatformCUDAWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        # The ctypes ABI is independent of the Python version, not of the OS/CPU.
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        return "py3", "none", platform


if not (Path(__file__).resolve().parent / "wishtrain" / LIBRARY).is_file():
    raise RuntimeError(
        f"Missing wishtrain/{LIBRARY}; build with CMake -DARGO_BUILD_BINDINGS=ON "
        "(or build_torch.cmd on Windows) before packaging"
    )

setup(
    name="wishtrain", version="0.1.0",
    description="WishTrain native BF16 CUDA optimizers for PyTorch",
    python_requires=">=3.10", install_requires=["torch>=2.11"],
    packages=["wishtrain"], package_data={"wishtrain": [LIBRARY]},
    cmdclass={"bdist_wheel": PlatformCUDAWheel},
)
