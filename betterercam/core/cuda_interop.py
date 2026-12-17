import ctypes
import glob
import os

import cupy as cp

from betterercam._libs.d3d11 import *
from betterercam._libs.dxgi import *

_CUDA_GRAPHICS_MAP_FLAGS_READ_ONLY = 1
_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
_cudart = None


def _load_cudart():
    global _cudart
    if _cudart is not None:
        return _cudart
    candidates = ["cudart64_12.dll"]
    for root in filter(None, (os.environ.get("CUDA_PATH"),)):
        candidates += glob.glob(os.path.join(root, "bin", "cudart64_*.dll"))
    try:
        import nvidia.cuda_runtime
        candidates += glob.glob(os.path.join(list(nvidia.cuda_runtime.__path__)[0], "bin", "cudart64_*.dll"))
    except ImportError:
        pass
    for c in candidates:
        try:
            _cudart = ctypes.WinDLL(c)
            break
        except OSError:
            continue
    if _cudart is None:
        raise OSError("cudart64_*.dll not found (set CUDA_PATH or pip install nvidia-cuda-runtime-cu12)")
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    _cudart.cudaGraphicsD3D11RegisterResource.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_uint]
    _cudart.cudaGraphicsResourceSetMapFlags.argtypes = [vp, ctypes.c_uint]
    _cudart.cudaGraphicsMapResources.argtypes = [ctypes.c_int, ctypes.POINTER(vp), vp]
    _cudart.cudaGraphicsUnmapResources.argtypes = [ctypes.c_int, ctypes.POINTER(vp), vp]
    _cudart.cudaGraphicsSubResourceGetMappedArray.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_uint, ctypes.c_uint]
    _cudart.cudaMemcpy2DFromArrayAsync.argtypes = [vp, sz, vp, sz, sz, sz, sz, ctypes.c_int, vp]
    _cudart.cudaGraphicsUnregisterResource.argtypes = [vp]
    return _cudart


def _check(err, what):
    if err != 0:
        raise RuntimeError(f"{what} failed with cudaError {err}")


# copies the capture region into CuPy memory over D3D11/CUDA interop, never touching system memory
class CudaRegionCopy:
    def __init__(self, device, width: int, height: int, n_buffers: int = 2):
        self._rt = _load_cudart()
        self._device = device
        self.width, self.height = width, height
        desc = D3D11_TEXTURE2D_DESC()
        desc.Width, desc.Height, desc.Format = width, height, DXGI_FORMAT_B8G8R8A8_UNORM
        desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1
        desc.SampleDesc.Quality = 0
        desc.Usage, desc.CPUAccessFlags, desc.BindFlags, desc.MiscFlags = D3D11_USAGE_DEFAULT, 0, 0, 0
        self.texture = ctypes.POINTER(ID3D11Texture2D)()
        device.device.CreateTexture2D(ctypes.byref(desc), None, ctypes.byref(self.texture))
        self._resource = ctypes.c_void_p()
        _check(self._rt.cudaGraphicsD3D11RegisterResource(
            ctypes.byref(self._resource), ctypes.cast(self.texture, ctypes.c_void_p), 0),
            "cudaGraphicsD3D11RegisterResource")
        _check(self._rt.cudaGraphicsResourceSetMapFlags(self._resource, _CUDA_GRAPHICS_MAP_FLAGS_READ_ONLY),
               "cudaGraphicsResourceSetMapFlags")
        # a ring so the previous frame stays valid while the next one is written
        self._buffers = [cp.empty((height, width, 4), dtype=cp.uint8) for _ in range(n_buffers)]
        self._next = 0
        self._box = D3D11_BOX()

    # BGRA (height, width, 4), written on CuPy's current stream
    def copy(self, src_texture, left: int, top: int) -> cp.ndarray:
        b = self._box
        b.left, b.top, b.front = left, top, 0
        b.right, b.bottom, b.back = left + self.width, top + self.height, 1
        self._device.im_context.CopySubresourceRegion(self.texture, 0, 0, 0, 0, src_texture, 0, ctypes.byref(b))
        out = self._buffers[self._next]
        self._next = (self._next + 1) % len(self._buffers)
        stream = ctypes.c_void_p(cp.cuda.get_current_stream().ptr)
        rt, res = self._rt, ctypes.byref(self._resource)
        _check(rt.cudaGraphicsMapResources(1, res, stream), "cudaGraphicsMapResources")
        try:
            arr = ctypes.c_void_p()
            _check(rt.cudaGraphicsSubResourceGetMappedArray(ctypes.byref(arr), self._resource, 0, 0),
                   "cudaGraphicsSubResourceGetMappedArray")
            _check(rt.cudaMemcpy2DFromArrayAsync(out.data.ptr, self.width * 4, arr, 0, 0, self.width * 4,
                                                 self.height, _CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                   "cudaMemcpy2DFromArrayAsync")
        finally:
            _check(rt.cudaGraphicsUnmapResources(1, res, stream), "cudaGraphicsUnmapResources")
        return out

    def release(self):
        # no module globals here: this also runs from __del__ during interpreter shutdown
        if self._resource is not None:
            self._rt.cudaGraphicsUnregisterResource(self._resource)
            self._resource = None
        if self.texture:
            self.texture.Release()
            self.texture = None
