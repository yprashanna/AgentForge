from setuptools import setup, find_packages

setup(
    name="agentforge",
    version="1.0.0",
    description="Autonomous multi-agent AI orchestration framework — 100% free",
    author="AgentForge Contributors",
    # 3.11 is the target. 3.12 likely works but hasn't been tested against
    # all wheel combinations (especially faiss-cpu + sentence-transformers).
    python_requires=">=3.11,<3.13",
    packages=find_packages(exclude=["tests*", "ui*"]),
    install_requires=[
        "langchain-core>=0.3.0,<1.0.0",
        "groq>=0.9.0",
        "google-generativeai>=0.8.0",
        "sentence-transformers>=3.0.0",
        "faiss-cpu>=1.8.0",
        "fastapi>=0.112.0,<1.0.0",
        "uvicorn[standard]>=0.30.0",
        "streamlit>=1.37.0",
        "python-dotenv>=1.0.0",
        "pydantic>=2.8.0,<3.0.0",
        "loguru>=0.7.0",
        "tenacity>=8.5.0",
        "pypdf>=4.3.0",
        "python-docx>=1.1.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.3.0",
            "pytest-asyncio>=0.23.0",
            "pytest-cov>=5.0.0",
            "black>=24.0.0",
            "ruff>=0.6.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "agentforge-api=api.main:app",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
