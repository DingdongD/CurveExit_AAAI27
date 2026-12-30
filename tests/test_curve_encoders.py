"""Direct source-helper and rebuilt sampler regressions for the encoding fix.

The decoder is an independent Skilling inverse reference. Native probes compile
the actual production helper bodies; the CUDA probe executes those device bodies.
"""
import ctypes
from functools import lru_cache
import importlib
import importlib.util
import itertools
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from src.encoding import hilbert_encode, morton_encode


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("python", "cpu", "cuda_host", "cuda")


def _require_cuda_extension():
    if not torch.cuda.is_available() or importlib.util.find_spec('_fps_curve_cuda') is None:
        pytest.skip("CUDA device and rebuilt optional extension required")


def _extract_function(source, name):
    start = source.index("uint32_t " + name + "(")
    start = source.rfind("\n", 0, start) + 1
    body = source.index("{", start)
    depth, end = 1, body + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


@lru_cache(None)
def _reference_point(code, bits):
    x = [sum(((code >> (3*k + 2-d)) & 1) << k for k in range(bits)) for d in range(3)]
    t = x[2] >> 1
    for i in range(2, 0, -1):
        x[i] ^= x[i-1]
    x[0] ^= t
    q = 2
    while q != 2 << (bits-1):
        p = q - 1
        for i in range(2, -1, -1):
            if x[i] & q:
                x[0] ^= p
            else:
                t = (x[0] ^ x[i]) & p
                x[0] ^= t
                x[i] ^= t
        q <<= 1
    return tuple(x)


@lru_cache(None)
def _reference_grid(bits):
    return np.asarray([_reference_point(i, bits) for i in range(1 << (3*bits))], dtype=np.uint32)


def _morton_reference(points):
    result = np.zeros(len(points), dtype=np.uint32)
    for bit in range(10):
        for dim in range(3):
            result |= ((points[:, dim] >> bit) & 1) << (3*bit+dim)
    return result


@pytest.fixture(scope="module")
def native_probe(tmp_path_factory):
    directory = tmp_path_factory.mktemp("production_curve_probe")
    cpu = (ROOT / "csrc/fps_curve.cpp").read_text()
    cuda = (ROOT / "csrc/fps_curve_cuda.cu").read_text()
    cpu_functions = "\n".join(_extract_function(cpu, n) for n in ("spread_bits", "morton3d", "hilbert3d"))
    gpu_functions = "\n".join(_extract_function(cuda, n) for n in ("spread_bits_d", "morton3d_d", "hilbert3d_d"))
    host_gpu = gpu_functions.replace("__device__", "").replace("__forceinline__", "inline")
    source = "#include <cstdint>\nnamespace cpu {\n" + cpu_functions + "\n}\n"
    source += "namespace cuda_host {\n" + host_gpu + "\n}\n"
    for namespace, suffix in (("cpu", ""), ("cuda_host", "_d")):
        source += f'''extern "C" int encode_{namespace}(const uint32_t* p, uint32_t* out, int n, int bits, int curve) {{
            for (int i=0; i<n; ++i) out[i] = curve ? {namespace}::hilbert3d{suffix}(p[3*i],p[3*i+1],p[3*i+2],bits)
                : {namespace}::morton3d{suffix}(p[3*i],p[3*i+1],p[3*i+2]);
            return 0;
        }}\n'''
    (directory / "host.cpp").write_text(source)
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(directory/"host.cpp"),
                    "-o", str(directory/"host.so")], check=True, capture_output=True)
    return dict(directory=directory, host=ctypes.CDLL(str(directory/"host.so")), gpu_functions=gpu_functions)


@pytest.fixture(scope="module")
def device_probe(native_probe):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available; this is not a device-validation pass")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc is required to validate the actual device helpers")
    directory = native_probe["directory"]
    source = "#include <cstdint>\n#include <cuda_runtime.h>\n" + native_probe["gpu_functions"]
    source += r'''
    __global__ void encode_probe(const uint32_t* p, uint32_t* out, int n, int bits, int curve) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if (i<n) out[i]=curve ? hilbert3d_d(p[3*i],p[3*i+1],p[3*i+2],bits)
                              : morton3d_d(p[3*i],p[3*i+1],p[3*i+2]);
    }
    extern "C" int encode_cuda(const uint32_t* p, uint32_t* out, int n, int bits, int curve) {
        uint32_t *dp=nullptr, *dout=nullptr;
        cudaError_t e=cudaMalloc((void**)&dp,3*n*sizeof(uint32_t));
        if (e!=cudaSuccess) return (int)e;
        e=cudaMalloc((void**)&dout,n*sizeof(uint32_t));
        if(e==cudaSuccess) e=cudaMemcpy(dp,p,3*n*sizeof(uint32_t),cudaMemcpyHostToDevice);
        if(e==cudaSuccess) {
            encode_probe<<<(n+255)/256,256>>>(dp,dout,n,bits,curve);
            e=cudaGetLastError();
        }
        if(e==cudaSuccess) e=cudaMemcpy(out,dout,n*sizeof(uint32_t),cudaMemcpyDeviceToHost);
        cudaFree(dp); cudaFree(dout);
        return (int)e;
    }
    '''
    (directory/"device.cu").write_text(source)
    major, minor = torch.cuda.get_device_capability()
    subprocess.run([nvcc, "-O3", "--use_fast_math", "-std=c++17", f"-arch=sm_{major}{minor}", "-shared",
                    "-Xcompiler=-fPIC", str(directory/"device.cu"), "-o", str(directory/"device.so")],
                   check=True, capture_output=True)
    return ctypes.CDLL(str(directory/"device.so"))


@pytest.fixture(params=BACKENDS)
def encoder(request, native_probe):
    backend = request.param
    if backend == "python":
        def run(points, bits, curve):
            tensor = torch.from_numpy(points.astype(np.int64))
            result = hilbert_encode(tensor, bits) if curve == "hilbert" else morton_encode(tensor)
            return result.cpu().numpy().astype(np.uint32)
        return run
    library = request.getfixturevalue("device_probe") if backend == "cuda" else native_probe["host"]
    function = getattr(library, "encode_" + backend)
    array = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    function.argtypes = (array, array, ctypes.c_int, ctypes.c_int, ctypes.c_int)
    function.restype = ctypes.c_int
    def run(points, bits, curve):
        points = np.ascontiguousarray(points, dtype=np.uint32)
        output = np.empty(len(points), dtype=np.uint32)
        status = function(points, output, len(points), bits, int(curve == "hilbert"))
        assert status == 0, f"native/CUDA error {status}"
        return output
    return run


def test_high_bits_and_skilling_example(encoder):
    points = np.asarray([(0,0,0), (1,0,0), (256,0,0), (512,0,0), (1,1,1)], dtype=np.uint32)
    np.testing.assert_array_equal(encoder(points, 10, "morton"), _morton_reference(points))
    np.testing.assert_array_equal(encoder(points[[0,4]], 10, "hilbert"), [0,5])
    np.testing.assert_array_equal(encoder(np.asarray([[5,0,3]], dtype=np.uint32), 3, "hilbert"), [478])


@pytest.mark.parametrize("bits", range(1, 7))
def test_hilbert_complete_grid_reference_bijection_and_face_adjacency(encoder, bits):
    points = _reference_grid(bits)
    codes = encoder(points, bits, "hilbert")
    np.testing.assert_array_equal(codes, np.arange(len(points), dtype=np.uint32))
    assert len(np.unique(points, axis=0)) == len(points)
    assert np.all(np.sum(np.abs(np.diff(points.astype(np.int32), axis=0)), axis=1) == 1)


def test_morton_all_ten_bit_axis_values_and_random_points(encoder):
    points = np.zeros((3072, 3), dtype=np.uint32)
    for dim in range(3):
        points[1024*dim:1024*(dim+1),dim] = np.arange(1024, dtype=np.uint32)
    rng = np.random.default_rng(494)
    points = np.concatenate([points, rng.integers(0,1024,(10000,3),dtype=np.uint32)])
    np.testing.assert_array_equal(encoder(points, 10, "morton"), _morton_reference(points))


@pytest.mark.parametrize("bits", range(1, 11))
def test_hilbert_random_and_boundary_indices_at_every_supported_depth(encoder, bits):
    rng = np.random.default_rng(20261101 + bits)
    count = 1 << (3*bits)
    codes = np.concatenate([np.asarray([0,1,count//2,count-2,count-1], dtype=np.uint32),
                            rng.integers(0,count,4096,dtype=np.uint32)])
    points = np.asarray([_reference_point(int(c), bits) for c in codes], dtype=np.uint32)
    np.testing.assert_array_equal(encoder(points, bits, "hilbert"), codes)


def _dense_integer_fps(points, samples, start):
    points = np.asarray(points, dtype=np.int64)
    mdt = np.full(len(points), np.iinfo(np.int64).max, dtype=np.int64)
    selected, current = [], start
    for _ in range(samples):
        selected.append(current)
        distance = np.sum((points-points[current])**2, axis=1)
        mdt = np.minimum(mdt, distance)
        mdt[selected] = -1
        current = int(np.argmax(mdt))
    return np.asarray(selected, dtype=np.int64)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("method", ["hsfc", "curveexit"])
@pytest.mark.parametrize("curve", ["hilbert", "morton"])
@pytest.mark.parametrize("cloud", ["random_grid", "duplicates", "degenerate"])
@pytest.mark.parametrize("start", [0,17])
def test_rebuilt_fps_preserves_dense_sequence_across_layouts(device, method, curve, cloud, start):
    if device == "cuda":
        _require_cuda_extension()
    rng = np.random.default_rng(494)
    points = rng.integers(0,16,(128,3),dtype=np.int32)
    points[0], points[1] = (0,0,0), (15,15,15)
    if cloud == "duplicates":
        points = np.tile(points[:8], (16,1))
    elif cloud == "degenerate":
        points[:] = 0
    expected = _dense_integer_fps(points, 32, start)
    # Integer coordinates scaled by 1/16 keep FP32/FMA distances exact. The
    # 20-bit encoded grid has exact step (2**20-1)/15 = 69905 here.
    xyz = points.astype(np.float32) / 16
    if device == "cuda":
        xyz = torch.from_numpy(xyz).cuda()
    cpu_api = importlib.import_module("src.fps_cpp")
    cuda_api = importlib.import_module("src.fps_cuda")
    curve_api = importlib.import_module("src.fps_bitexit_curve")
    for bits, leaf in itertools.product((1,3,10), (32,64,128)):
        if method == "hsfc":
            function = cpu_api.bucket_fps_cpp if device == "cpu" else cuda_api.bucket_fps_cuda_tensor
            actual = function(xyz,32,curve=curve,bucket_size=leaf,start_idx=start,bits=bits)
        else:
            function = curve_api.bitexit_v2_curve_FPS_cpp if device == "cpu" else curve_api.bitexit_v2_curve_FPS_cuda
            kwargs = dict(curve=curve,bucket_size=leaf,start_idx=start,curve_bits=bits,bitexit_bits=20)
            if device == "cuda":
                kwargs["return_tensor"] = True
            actual = function(xyz,32,**kwargs)
        if isinstance(actual, torch.Tensor):
            actual = actual.detach().cpu().numpy()
        np.testing.assert_array_equal(np.asarray(actual), expected,
                                      err_msg=f"{device}/{method}/{curve}/{cloud}/{start}/{bits}/{leaf}")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("curve", ["hilbert", "morton"])
def test_rebuilt_large_cloud_sequence_on_multi_launch_path(device, curve):
    if device == "cuda":
        _require_cuda_extension()
    points = np.random.default_rng(20261101).integers(0,16,(10000,3),dtype=np.int32)
    points[0], points[1] = (0,0,0), (15,15,15)
    expected = _dense_integer_fps(points,32,17)
    xyz = points.astype(np.float32)/16
    if device == "cuda":
        xyz = torch.from_numpy(xyz).cuda()
    cpu_api = importlib.import_module("src.fps_cpp")
    cuda_api = importlib.import_module("src.fps_cuda")
    curve_api = importlib.import_module("src.fps_bitexit_curve")
    hsfc = cpu_api.bucket_fps_cpp if device == "cpu" else cuda_api.bucket_fps_cuda_tensor
    args = dict(curve=curve,bucket_size=32,start_idx=17)
    actual = hsfc(xyz,32,bits=10,**args)
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()
    np.testing.assert_array_equal(actual,expected)
    ce = curve_api.bitexit_v2_curve_FPS_cpp if device == "cpu" else curve_api.bitexit_v2_curve_FPS_cuda
    if device == "cuda":
        args["return_tensor"] = True
    actual = ce(xyz,32,curve_bits=10,bitexit_bits=20,**args)
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize("n", [129,4097])
@pytest.mark.parametrize("curve", ["hilbert","morton"])
@pytest.mark.parametrize("path", ["tensor","host_stats"])
def test_curveexit_cuda_zero_radius_excludes_selected_and_padded_lanes(n, curve, path):
    _require_cuda_extension()
    from src.fps_bitexit_curve import bitexit_v2_curve_FPS_cuda
    xyz = np.zeros((n,3),dtype=np.float32)
    samples = n if n == 129 else 40
    expected = np.asarray([17] + [i for i in range(n) if i != 17],dtype=np.int64)[:samples]
    kwargs = dict(curve=curve,bucket_size=32,start_idx=17,curve_bits=10,bitexit_bits=20)
    if path == "tensor":
        actual = bitexit_v2_curve_FPS_cuda(torch.from_numpy(xyz).cuda(),samples,
                                         return_tensor=True,**kwargs).cpu().numpy()
    else:
        actual = bitexit_v2_curve_FPS_cuda(xyz,samples,return_stats=True,**kwargs).indices
    np.testing.assert_array_equal(actual,expected)
    assert len(np.unique(actual)) == samples

def test_two_hilbert_conventions():
    from methods.CurveExit.hilbert_rcs import encode, decode, gate_certificate
    from methods.CurveExit.encoding import sort_by_curve
    from src import fps_batch
    assert gate_certificate()["all_passed"]
    assert encode((5, 0, 3), 3) == 494
    assert decode(494, 3) == (5, 0, 3)
    points = torch.tensor([[5, 0, 3], [0, 0, 0], [7, 7, 7]])
    assert sort_by_curve(points, 'hilbert_rcs', 3)[3][0] == 494
    assert sort_by_curve(points, 'hilbert', 3)[3][0] == 478
    assert fps_batch(points.float(), 2, method="hilbert_rcs_py", bits=3).tolist() == [0, 2]


@pytest.mark.parametrize("depth", range(1, 5))
def test_rcs_grid(depth):
    from methods.CurveExit.hilbert_rcs import encode, decode
    previous = None
    for code in range(1 << (3 * depth)):
        point = decode(code, depth)
        assert encode(point, depth) == code
        if previous is not None:
            assert sum(abs(x-y) for x, y in zip(previous, point)) == 1
        previous = point


def test_out_of_range_morton_is_not_truncated():
    with pytest.raises(ValueError):
        morton_encode(torch.tensor([[1024, 0, 0]]))
    from src.fps_cpp import bucket_fps_cpp
    points = np.eye(3, dtype=np.float32)
    with pytest.raises(RuntimeError, match="bits"):
        bucket_fps_cpp(points, 2, curve="morton", bits=11)
    with pytest.raises(RuntimeError, match="curve"):
        bucket_fps_cpp(points, 2, curve="hilbert_rcs")


def test_rcs_random_round_trip_and_table_reference():
    from methods.CurveExit.hilbert_rcs import encode, decode
    points = np.random.default_rng(494).integers(0, 1024, (10000, 3)).tolist()
    standard = hilbert_encode(torch.tensor(points), 10).tolist()
    for point, code in zip(points, standard):
        assert encode(point, 10, state="S") == code
        assert decode(encode(point, 10), 10) == tuple(point)
