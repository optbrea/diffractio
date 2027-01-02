#!/usr/bin/env python3

"""The setup script."""

from setuptools import find_packages, setup

with open("README.rst", encoding="utf8") as readme_file:
    readme = readme_file.read()

with open("HISTORY.rst", encoding="utf8") as history_file:
    history = history_file.read()

with open("requirements.txt", encoding="utf8") as req:
    requirements = [line.strip() for line in req if line.strip() and not line.startswith("#")]

# Optional groups: pip install "diffractio[3d]", "diffractio[all]", ...
# Their modules are imported only by the functions that use them.
extras_require = {
    "3d": ["pyvista[jupyter]"],  # draw, save_html, video_isovalue, Scalar_mask_XYZ.stl
    "cad": ["build123d", "pyvista"],  # Scalar_mask_XYZ.cad with build123d solids and .step files (needs numpy >= 2)
    "dxf": ["ezdxf"],  # Scalar_mask_XY.dxf, Scalar_mask_XZ.dxf
    "gdsii": ["gdstk"],  # Scalar_mask_XY.gdsii, Scalar_mask_XY.save_gdsii
    "excel": ["pandas", "openpyxl"],  # utils_optics.refractive_index
    "h5": ["h5py"],  # save_data and load_data in .h5 (HDF5) files
    "slm": ["opencv-python", "screeninfo"],  # Scalar_field_XY.send_image_screen
    "notebooks": ["ipykernel", "ipywidgets", "ipympl>=0.9.3", "PySide6"],  # %matplotlib widget / qt
}
extras_require["all"] = sorted({package for group in extras_require.values() for package in group})
# GPU (device="gpu"): CuPy for CUDA 12, not in "all" (it needs an NVIDIA card). For other versions of CUDA,
# install the package of CuPy for that version (https://docs.cupy.dev/en/stable/install.html).
extras_require["gpu"] = ["cupy-cuda12x"]

setup(
    author="Luis Miguel Sanchez Brea",
    author_email="optbrea@ucm.es",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Natural Language :: English",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
    ],
    description="Optical Diffraction and Interference (scalar and vectorial)",
    install_requires=requirements,
    extras_require=extras_require,
    python_requires=">=3.10",
    license="GPLv3 license",
    # long_description=readme + '\n\n' + history,
    long_description=readme,
    long_description_content_type="text/x-rst",
    include_package_data=True,
    keywords=["diffractio", "optics", "diffraction", "interference", "BPM", "WPM", "CZT", "RS", "VRS", "VCZT", "FPWPM"],
    name="diffractio",
    packages=find_packages(include=["diffractio"]),
    url="https://github.com/optbrea/diffractio",
    version="2.1.0",
    zip_safe=False,
)
