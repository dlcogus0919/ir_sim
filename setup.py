from setuptools import setup, find_packages

setup(
    name='ir_sim',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'matplotlib',
        'scipy',
        'pyyaml',
        'pillow',
        'pynput',
    ],
    python_requires='>=3.7',
)
