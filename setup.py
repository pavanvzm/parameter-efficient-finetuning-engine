"""Setup script for Parameter-Efficient Fine-Tuning Engine."""

from pathlib import Path

from setuptools import find_namespace_packages, setup

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="peft-engine",
    version="0.1.0",
    description="Production-ready Parameter-Efficient LLM Fine-Tuning Engine",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Google ML Engineering Team",
    author_email="ml-engineering@google.com",
    url="https://github.com/google/parameter-efficient-finetuning-engine",
    package_dir={"": "src"},
    packages=find_namespace_packages(where="src", include=["peft_engine*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS :: MacOS X",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "datasets>=2.18.0",
        "accelerate>=0.28.0",
        "peft>=0.10.0",
        "bitsandbytes>=0.43.0",
        "unsloth>=2024.5.0",
        "wandb>=0.16.0",
        "pandas>=2.1.0",
        "pyyaml>=6.0.0",
        "fastapi>=0.110.0",
        "uvicorn[standard]>=0.27.0",
        "pydantic>=2.5.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "pytest-cov>=5.0.0",
            "black>=24.0.0",
            "isort>=5.13.0",
            "mypy>=1.8.0",
            "ruff>=0.3.0",
        ],
        "eval": [
            "evaluate>=0.4.0",
            "rouge-score>=0.1.2",
            "scikit-learn>=1.4.0",
        ],
        "api": [
            "fastapi>=0.110.0",
            "uvicorn[standard]>=0.27.0",
        ],
        "docs": [
            "mkdocs>=1.5.0",
            "mkdocs-material>=9.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "peft-train=scripts.train:main",
            "peft-evaluate=scripts.evaluate:main",
            "peft-inference=scripts.inference:main",
            "peft-convert=scripts.convert_to_hf:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
