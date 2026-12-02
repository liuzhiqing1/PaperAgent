"""Paper chunking, dense/sparse retrieval, rank fusion, and cross-encoder reranking."""

import os
import sys

# Configure before importing FAISS/PyTorch: their bundled OpenMP runtimes can
# crash during multithreaded synchronization on macOS. Honor explicit overrides.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
