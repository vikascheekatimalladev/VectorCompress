"""Measurement helpers for repeatable local trials."""
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
import os
import platform
import threading
from time import perf_counter_ns
import tracemalloc

try:
    import psutil
except ImportError:
    psutil = None


def environment():
    packages = {}
    for name in ("numpy","Pillow","scipy","scikit-learn","scikit-image","streamlit",
                 "plotly","psutil","threadpoolctl","pandas","opencv-python-headless","pytest"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    try:
        from threadpoolctl import threadpool_info
        libs = [{k:lib.get(k) for k in ("internal_api","version","num_threads","architecture")}
                for lib in threadpool_info()]
    except ImportError:
        libs = []
    return dict(os=platform.system(),release=platform.release(),machine=platform.machine(),
                python=platform.python_version(),cpu=platform.processor(),logical_cores=os.cpu_count(),
                ram_bytes=psutil.virtual_memory().total if psutil else None,
                packages=packages,numerical_libraries=libs,seed=23)


def timed(record, key, function, *args, **kwargs):
    start = perf_counter_ns()
    value = function(*args, **kwargs)
    record[key] = (perf_counter_ns()-start)/1e6
    return value


@contextmanager
def memory(record):
    """Poll process RSS. Baseline-subtracted values can be zero after allocator reuse."""
    if psutil:
        process = psutil.Process()
        base = peak = process.memory_info().rss
        stop = threading.Event()

        def sample():
            nonlocal peak
            while not stop.wait(.002):
                peak = max(peak,process.memory_info().rss)

        thread = threading.Thread(target=sample,daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            peak = max(peak,process.memory_info().rss)
            record.update(memory_kind="Process RSS sampled every 2 ms",peak_mib=peak/2**20,
                          rise_mib=(peak-base)/2**20)
    elif not tracemalloc.is_tracing():
        tracemalloc.start()
        try:
            yield
        finally:
            _,peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            record.update(memory_kind="Traced allocations only",peak_mib=peak/2**20,rise_mib=None)
    else:
        record.update(memory_kind="Unavailable",peak_mib=None,rise_mib=None)
        yield
