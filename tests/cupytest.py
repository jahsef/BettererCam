import cupy as cp
import time

# Simulate 1080p BGRA frame on GPU
frame = cp.random.randint(0, 256, (1080, 1920, 4), dtype=cp.uint8)

# Benchmark CuPy processing (RGB conversion + rotation)
start = time.time()
for _ in range(1000):
    out = frame[:, :, [2, 1, 0]]  # RGB conversion
    out = cp.rot90(out)  # Rotation
cp.cuda.Stream.null.synchronize()
print(f"CuPy FPS: {1000 / (time.time() - start):.0f}")