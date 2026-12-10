from setuptools import setup, find_packages

setup(
    name="neuroblocks",
    use_scm_version={"write_to": "neuroblocks/_version.py"},
    setup_requires=["setuptools_scm"],
    include_package_data=True,
    author="David Aquilué-Llorens",
    author_email="david.aquilue@upf.edu",
    description="Utility functions for neuroimaging and Alzheimer's research",
    long_description=open("Readme.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/your_toolbox",
    packages=find_packages(),
    install_requires=["numpy", "pandas", "nibabel", "nilearn", "neuromaps"],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)
