"""Import FIRST in every entry script: cap threads at 2 and lower process priority (shared laptop rule)."""
import os, sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = os.environ.get("NTHREADS", "2")
if sys.platform == "win32" and not os.environ.get("NO_LOW_PRIORITY"):
    import ctypes
    k = ctypes.windll.kernel32
    k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
else:
    try:
        os.nice(10)
    except Exception:
        pass
