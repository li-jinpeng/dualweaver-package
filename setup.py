import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="dualweaver",
    version="0.1.0",
    author="Jinpeng Li",
    author_email="li-jp23@mails.tsinghua.edu.cn",
    description="DualWeaver: A PyPI package for adapting Hugging Face Time Series Foundation Models with Synergistic Feature Weaving.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    # url="https://github.com/li-jinpeng/dualweaver", # Update if you have a github repo
    packages=setuptools.find_packages(),
    install_requires=[
        "datasets",
        "gluonts",
        "numpy==2.1.3",
        "pandas",
        "pyarrow",
        "torch==2.4.0",
        "transformers==4.40.1",
        "arch",
        "tqdm",
        "torchmetrics",
        "scipy",
        "safetensors",
        "pyarrow",
        "matplotlib",
        "accelerate",
        "h5py"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires='>=3.8',
)
