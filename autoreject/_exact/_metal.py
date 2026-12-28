"""Exact cross-validated loss on the GPU of a Mac, with Metal.

Metal has no double precision. The losses that are too close to the minimum are
computed again on the host, see _gpu.SETTLE_RTOL.
"""
# License: BSD-3-Clause

import struct
import sys

import Metal
import numpy as np
import objc

from . import _gpu, _gpu_pruning
from ._common import check_data
from ._gpu import RANK_BLOCK

_CHUNK_MB = 1024  # for the constants of the thresholds
_SIMD_WIDTH = 32  # threads per SIMD group on Apple GPUs
_cache = dict()
dtype = np.float32

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
#define REAL float
#define LONG ulong
#define KERNEL kernel
#define IN(T) device const T*
#define OUT(T) device T*
#define PARAM(T) constant T&
#define BUF(i) [[buffer(i)]]
#define GRID , uint thread_ [[thread_position_in_grid]]
#define THREAD thread_
"""

_THRESH_KERNELS = r"""
// n epochs, C channels, T times, R median ranks in this chunk, B blocks of time
// points, W threads per threadgroup, h test epochs on each side of the median.
struct ThreshParams { uint n, C, T, R, B, W, h; };

// Rank of every epoch at every (channel, time), by counting. Ties go to the first
// epoch in peak-to-peak order. Grid: (time, block of epochs, channel).
kernel void rank_epochs(
    device const float* x      [[buffer(0)]],  // (C, n, T), by peak-to-peak
    device ushort*      rank   [[buffer(1)]],  // (C, n, T)
    device float*       sorted [[buffer(2)]],  // (C, n, T), by value
    constant ThreshParams&    q      [[buffer(3)]],
    uint3 id [[thread_position_in_grid]])
{
    const uint first = id.y * RANK_BLOCK;
    const uint base = id.z * q.n * q.T + id.x;
    const uint count = min(uint(RANK_BLOCK), q.n - first);
    float v[RANK_BLOCK];
    ushort k[RANK_BLOCK];
    for (uint i = 0; i < count; ++i) {
        v[i] = x[base + (first + i) * q.T];
        k[i] = 0;
    }
    for (uint j = 0; j < q.n; ++j) {
        const float w = x[base + j * q.T];
        for (uint i = 0; i < count; ++i)
            k[i] += ushort(w < v[i] || (w == v[i] && j < first + i));
    }
    for (uint i = 0; i < count; ++i) {
        rank[base + (first + i) * q.T] = k[i];
        sorted[base + uint(k[i]) * q.T] = v[i];
    }
}

// Constants of the expected square, in two steps because the inner sum depends on
// p and a through d = p - a only. First the sum over b, the kept test epochs above
// the median. Grid: (d, u, median rank).
kernel void constants_upper(
    device const float*  law    [[buffer(0)]],  // (population, kept, drawn)
    device const short2* lim    [[buffer(1)]],  // first and last drawn count
    device float4*       up     [[buffer(2)]],
    device const uint*   ranks  [[buffer(3)]],
    device const uint*   pop_of [[buffer(4)]],
    device const uint*   off_up [[buffer(5)]],
    constant ThreshParams&     q      [[buffer(6)]],
    uint3 id [[thread_position_in_grid]])
{
    const uint r = ranks[id.z], above = q.n - 1 - r, d = id.x, u = id.y;
    if (d > r || u > above) return;
    const uint row = pop_of[above] * q.n + u;
    device const float* pr = law + row * (q.h + 1);
    float4 s = 0;
    for (int b = lim[row].x; b <= lim[row].y; ++b) {
        const float k = float(int(u) - b), train = float(d) + k;
        if (train == 0) continue;
        const float spread = u ? float(b) * k / float(u) : 0.0f;
        s += float4(1.0f, k, k * k, spread) * (pr[b] / (train * train));
    }
    up[off_up[id.z] + u * (r + 1) + d] = s;
}

// Then the sum over a, the kept test epochs below the median. The table is indexed
// by [kept epochs other than the median][p], so that the threads of a group, which
// share the first index, read neighbouring entries. Grid: (p, u, median rank).
kernel void constants_lower(
    device const float*  law     [[buffer(0)]],
    device const short2* lim     [[buffer(1)]],
    device const float4* up      [[buffer(2)]],
    device const uint*   ranks   [[buffer(3)]],
    device const uint*   pop_of  [[buffer(4)]],
    device const uint*   off_up  [[buffer(5)]],
    constant ThreshParams&     q       [[buffer(6)]],
    device float*        tab     [[buffer(7)]],
    device const uint*   off_tab [[buffer(8)]],
    uint3 id [[thread_position_in_grid]])
{
    const uint r = ranks[id.z], above = q.n - 1 - r, p = id.x, u = id.y;
    if (p > r || u > above) return;
    const uint row = pop_of[r] * q.n + p;
    device const float* pr = law + row * (q.h + 1);
    device const float4* f = up + off_up[id.z] + u * (r + 1);
    float c[5] = {0, 0, 0, 0, 0};
    for (int a = lim[row].x; a <= lim[row].y; ++a) {
        const int d = int(p) - a;
        const float y = pr[a], fd = float(d);
        const float4 e = f[d];
        c[0] += y * fd * fd * e.x;
        c[1] += y * fd * e.y;
        c[2] += y * e.z;
        c[3] += p ? y * float(a) * fd / float(p) * e.x : 0.0f;
        c[4] += y * e.w;
    }
    const uint total = p + u, width = min(r, above) + 1;
    const uint p0 = total > above ? total - above : 0;
    device float* out = tab + off_tab[id.z] + (total * width + p - p0) * 5;
    for (uint i = 0; i < 5; ++i) out[i] = c[i];
}

// Expected square of every candidate, summed over time points and over the median
// ranks of one thread. One threadgroup per (block of ranks, channel, block of time
// points), one thread per time point.
kernel void sweep(
    device const float*  x       [[buffer(0)]],
    device const ushort* rank    [[buffer(1)]],
    device const float*  sorted  [[buffer(2)]],
    device const float*  tab     [[buffer(3)]],
    device const uint*   off_tab [[buffer(4)]],
    device const uint*   ranks   [[buffer(5)]],
    device float*        out     [[buffer(6)]],
    constant ThreshParams&     q       [[buffer(7)]],
    device const float*  weight  [[buffer(8)]],
    threadgroup float*   part    [[threadgroup(0)]],  // (simdgroups, n)
    uint gid    [[threadgroup_position_in_grid]],
    uint thread_ [[thread_position_in_threadgroup]],
    uint simd   [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint n_simd [[simdgroups_per_threadgroup]])
{
    const uint c = (gid / q.B) % q.C, first = gid / q.B / q.C * N_RANKS;
    const uint t = (gid % q.B) * q.W + thread_;
    const bool active = t < q.T;
    const uint base = c * q.n * q.T + (active ? t : 0);
    // running mean and sum of squares, relative to the median, on both sides
    float med[N_RANKS], mp[N_RANKS], sp[N_RANKS], mu[N_RANKS], su[N_RANKS];
    float w[N_RANKS];
    uint r[N_RANKS], np[N_RANKS], seen[N_RANKS];
    device const float* table[N_RANKS];
    for (uint i = 0; i < N_RANKS; ++i) {
        const bool valid = first + i < q.R;
        const uint j = valid ? first + i : first;
        r[i] = ranks[j];
        w[i] = valid ? weight[j] : 0.0f;
        table[i] = tab + off_tab[j];
        med[i] = sorted[base + r[i] * q.T];
        mp[i] = sp[i] = mu[i] = su[i] = 0;
        np[i] = seen[i] = 0;
    }
    for (uint g = 0; g < q.n; ++g) {
        float sq = 0;
        if (active) {
            const float y = x[base + g * q.T];
            const uint k = rank[base + g * q.T];
            for (uint i = 0; i < N_RANKS; ++i) {
                const float v = y - med[i];
                if (k < r[i]) {
                    np[i] += 1;
                    const float e = v - mp[i];
                    mp[i] += e / float(np[i]);
                    sp[i] += e * (v - mp[i]);
                } else if (k == r[i]) {
                    seen[i] = 1;  // the median epoch is never in the train set
                }
                const uint total = g + 1 - seen[i], p = np[i], u = total - p;
                if (k > r[i]) {
                    const float e = v - mu[i];
                    mu[i] += e / float(u);
                    su[i] += e * (v - mu[i]);
                }
                const uint above = q.n - 1 - r[i], width = min(r[i], above) + 1;
                const uint p0 = total > above ? total - above : 0;
                device const float* z = table[i] + (total * width + p - p0) * 5;
                float s = z[0] * mp[i] * mp[i] + 2.0f * z[1] * mp[i] * mu[i]
                          + z[2] * mu[i] * mu[i];
                if (p > 1) s += z[3] * sp[i] / float(p - 1);
                if (u > 1) s += z[4] * su[i] / float(u - 1);
                sq += w[i] * s;
            }
        }
        const float s = simd_sum(sq);
        if (lane == 0) part[simd * q.n + g] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = thread_; g < q.n; g += q.W) {
        float s = 0;
        for (uint i = 0; i < n_simd; ++i) s += part[i * q.n + g];
        out[gid * q.n + g] = s;
    }
}
"""


def _declare_owned_objects():
    """Tell PyObjC that the methods whose name starts with new return a reference.

    PyObjC 12 does not know it and adds its own, so buffers are never freed.
    Version 13.1 has the same declaration.
    """
    owned = {'type': b'@', 'already_retained': True}
    size = {'type': b'Q'}
    objc.registerMetaDataForSelector(
        b'NSObject', b'newCommandQueue', {'retval': owned})
    objc.registerMetaDataForSelector(
        b'NSObject', b'newBufferWithLength:options:',
        {'retval': owned, 'arguments': {2: size, 3: size}})


def _get_gpu():
    """Get the device, the queue and the kernels, compiled once per process."""
    if not _cache:
        device = Metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise RuntimeError('No GPU that supports Metal was found.')
        _declare_owned_objects()
        options = Metal.MTLCompileOptions.new()
        # by default, Metal reorders the operations
        if hasattr(options, 'setMathMode_'):
            options.setMathMode_(Metal.MTLMathModeSafe)
        else:  # before macOS 15
            options.setFastMathEnabled_(False)
        source = (
            _HEADER + '#define RANK_BLOCK %d\n' % RANK_BLOCK +
            '#define N_RANKS %du\n' % ThreshSums.ranks_per_thread +
            ''.join('#define %s %s\n' % item
                    for item in _gpu_pruning.macros(dtype).items()) +
            _THRESH_KERNELS + _gpu.CONSENSUS_KERNELS + _gpu_pruning.KERNELS)
        library, error = device.newLibraryWithSource_options_error_(
            source, options, None)
        if library is None:
            raise RuntimeError('Metal cannot compile the kernels: %s' % error)
        kernels = dict()
        for name in library.functionNames():
            kernels[name], error = \
                device.newComputePipelineStateWithFunction_error_(
                    library.newFunctionWithName_(name), None)
            if kernels[name] is None:
                raise RuntimeError('Metal cannot use %s: %s' % (name, error))
        _cache.update(
            device=device, queue=device.newCommandQueue(), kernels=kernels)
    return _cache['device'], _cache['queue'], _cache['kernels']


def check_device():
    """Raise an error if there is no GPU."""
    _get_gpu()


def _memory():
    """Get how many bytes can still be used: the GPU shares those of the host."""
    device = _get_gpu()[0]
    free = (device.recommendedMaxWorkingSetSize() -
            device.currentAllocatedSize())
    return min(_gpu.usable(free), _gpu.host_memory())


def _release():
    """Do nothing: no memory is cached."""


def _new(shape, dtype):
    """Get a buffer, and the array that views it."""
    count = int(np.prod(shape))
    size = max(16, count * np.dtype(dtype).itemsize)
    buffer = _get_gpu()[0].newBufferWithLength_options_(
        size, Metal.MTLResourceStorageModeShared)
    if buffer is None:
        raise MemoryError('Metal cannot allocate %d bytes.' % size)
    array = np.frombuffer(buffer.contents().as_buffer(size), dtype)
    return buffer, array[:count].reshape(shape)


def _check_command(command):
    """Raise an error if a finished command failed."""
    error = command.error()
    if error is None:
        return
    if (error.domain() == Metal.MTLCommandBufferErrorDomain and
            error.code() == Metal.MTLCommandBufferErrorOutOfMemory):
        raise MemoryError('Metal ran out of memory: %s' % error)
    raise RuntimeError('Metal failed: %s' % error)


def _run(jobs):
    """Run kernels one after the other.

    Parameters
    ----------
    jobs : list of tuple
        The name of each kernel; its arguments, as buffers, pairs of a buffer
        and an offset, or bytes; its number of threads, or of groups if it has
        shared memory; the size of the groups; the bytes of shared memory.
    """
    _, queue, kernels = _get_gpu()
    command = queue.commandBuffer()
    encoder = command.computeCommandEncoder()
    for name, args, grid, group, shared in jobs:
        encoder.setComputePipelineState_(kernels[name])
        for idx, arg in enumerate(args):
            if isinstance(arg, bytes):
                encoder.setBytes_length_atIndex_(arg, len(arg), idx)
            else:
                buffer, offset = arg if isinstance(arg, tuple) else (arg, 0)
                encoder.setBuffer_offset_atIndex_(buffer, offset, idx)
        grid, group = Metal.MTLSize(*grid), Metal.MTLSize(*group)
        if shared:
            encoder.setThreadgroupMemoryLength_atIndex_(shared, 0)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(grid, group)
        else:
            encoder.dispatchThreads_threadsPerThreadgroup_(grid, group)
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    _check_command(command)


# What _gpu_pruning needs. An array of the GPU is a buffer and its host view.
memory, release = _memory, _release


def shared(shape):
    """Get an array of the GPU, and the host array to fill it with."""
    buffer, array = _new(shape, dtype)
    return (buffer, array), array


def filled(x):
    """Get the array of the GPU once the host has filled it."""
    return x


def empty(shape, kind):
    """Get an array of the GPU."""
    return _new(shape, kind)


def send(values, kind=dtype):
    """Copy an array to the GPU."""
    values = np.asarray(values)
    buffer, array = _new(values.shape, kind)
    array[...] = values
    return buffer, array


def size(x):
    """Get the number of values of an array of the GPU."""
    return x[1].size


def sum_times(x, shape):
    """Get the sums over the last axis, on the host and in double precision."""
    return x[1].reshape(shape).sum(axis=-1, dtype=np.float64)


def run(name, n_threads, *args):
    """Run a kernel on arrays, packed parameters, and numbers."""
    args = [arg if isinstance(arg, bytes) else
            arg.tobytes() if isinstance(arg, np.ndarray) else arg[0]
            for arg in args]
    _run([(name, args, (n_threads, 1, 1), (32, 1, 1), 0)])


class ThreshSums(_gpu.BaseThreshSums):
    """Sums of expected squares of all thresholds, see _gpu.BaseThreshSums."""

    dtype, lim_dtype, pop_dtype = np.float32, np.int16, np.uint32
    ranks_per_thread = 4  # the epochs are read once for all of them
    chunk_mb = _CHUNK_MB
    memory, release = staticmethod(_memory), staticmethod(_release)

    def __init__(self, shape, n_pops, h):
        n_ch, n, n_t = shape
        device, _, kernels = _get_gpu()
        # time points swept by one group: its sums have to fit in shared memory
        n_simd = min(
            -(-n_t // _SIMD_WIDTH),
            kernels['sweep'].maxTotalThreadsPerThreadgroup() // _SIMD_WIDTH,
            device.maxThreadgroupMemoryLength() // (4 * n))
        # the kernels have 32-bit indices
        if n_simd < 1 or max(n_pops * n * (h + 1), n_ch * n * n_t) >= 2 ** 32:
            raise ValueError('The data are too large for this GPU, use another '
                             'backend.')
        self.group = _SIMD_WIDTH * n_simd
        self.shared = -(-4 * n * n_simd // 16) * 16
        self.buffers = list()
        super().__init__(shape, n_pops, h)

    def _array(self, shape, dtype):
        buffer, array = _new(shape, dtype)
        self.buffers.append(buffer)
        return array

    def _params(self, n_ranks):
        n_ch, n, n_t = self.shape
        return struct.pack('7I', n, n_ch, n_t, n_ranks, -(-n_t // self.group),
                           self.group, self.h)

    def start(self):
        n_ch, n, n_t = self.shape
        self.rank = _new(self.shape, np.uint16)[0]
        self.by_value = _new(self.shape, np.float32)[0]
        _run([('rank_epochs',
               [self.buffers[0], self.rank, self.by_value, self._params(0)],
               (n_t, -(-n // RANK_BLOCK), n_ch), (32, 8, 1), 0)])

    def sums(self, ranks, weights, table_sizes, upper_sizes):
        n_ch, n, n_t = self.shape
        if table_sizes.sum() >= 2 ** 32:
            raise ValueError('Too many epochs for this GPU, use another backend.')

        def send(values, dtype):
            buffer, array = _new((len(ranks),), dtype)
            array[:] = values
            return buffer

        x, law, lim, pop_of = self.buffers
        params = self._params(len(ranks))
        table = _new((table_sizes.sum(),), np.float32)[0]
        upper = _new((upper_sizes.sum(),), np.float32)[0]
        table_at = send(np.cumsum(table_sizes) - table_sizes, np.uint32)
        # the first step is made of vectors of four values
        upper_at = send((np.cumsum(upper_sizes) - upper_sizes) // 4, np.uint32)
        weights = send(weights, np.float32)
        grid = (int(ranks.max()) + 1, n - int(ranks.min()), len(ranks))
        ranks = send(ranks, np.uint32)
        n_blocks = -(-grid[2] // self.ranks_per_thread)
        n_groups = -(-n_t // self.group)
        out, sums = _new((n_blocks, n_ch, n_groups, n), np.float32)
        args = [law, lim, upper, ranks, pop_of, upper_at, params]
        _run([
            ('constants_upper', args, grid, (32, 8, 1), 0),
            ('constants_lower', args + [table, table_at], grid, (32, 8, 1), 0),
            ('sweep', [x, self.rank, self.by_value, table, table_at, ranks, out,
                       params, weights],
             (n_blocks * n_ch * n_groups, 1, 1), (self.group, 1, 1),
             self.shared)])
        return sums.sum(axis=(0, 2), dtype=np.float64)


def thresh_loss(X, m=None, n_jobs=1):
    """Get the exact loss of the thresholds, see the numba version."""
    X, m = check_data(X, m)
    if len(X) >= _gpu.MIN_PRUNED:
        return _gpu.pruned_thresh_loss(X, m, n_jobs, sys.modules[__name__])
    return _gpu.thresh_loss(X, m, n_jobs, ThreshSums)


class ConsensusLoss(_gpu.GpuConsensusLoss):
    """Exact loss of sets of kept epochs, on the GPU of a Mac."""

    dtype = np.float32
    chunk_mb = 4096
    memory, release = staticmethod(_memory), staticmethod(_release)

    def _load(self):
        self.b_tab, tab = _new(self.tab.shape, np.float32)
        tab[:] = self.tab
        self.b_keep, keep = _new(self.sets.shape, np.uint8)
        keep[:] = self.sets
        # shared by the blocks, which run one after the other
        n_coord = self.blocks[0].stop * self.shape[2]
        self.b_z, self.z = _new((self.n * n_coord,), np.float32)
        self.b_above = _new((2, len(self.ranks), n_coord), np.float32)[0]
        self.b_out, self.out = _new((len(self.sets) * n_coord,), np.float32)

    def _send(self, X, channels):
        """Set the data on the GPU, get the number of channels x time points."""
        shape = (self.n, channels.stop - channels.start, self.shape[2])
        self._scaled(X, channels, self.z[:np.prod(shape)].reshape(shape))
        return shape[1] * shape[2]

    def _sort(self, channels):
        n_coord = self._send(self.X, channels)
        order = _new((self.n, n_coord), np.uint16)[0]
        by_value = _new((self.n, n_coord), np.float32)[0]
        n_threads = n_coord * -(-self.n // RANK_BLOCK)
        _run([('order_epochs',
               [self.b_z, order, by_value, self._params(n_coord)],
               (n_threads, 1, 1), (256, 1, 1), 0)])
        return order, by_value

    def _sums(self, epochs, channels, X_interp):
        n_coord, n_sets = self._send(X_interp, channels), len(self.sets)
        _run([('consensus',
               [self.b_z, *epochs, self._params(n_coord, idx),
                (self.b_keep, idx * self.n), self.b_tab, self.b_above,
                (self.b_out, idx * n_coord * 4)],
               (n_coord, 1, 1), (256, 1, 1), 0) for idx in range(n_sets)])
        out = self.out[:n_sets * n_coord].reshape(n_sets, -1, self.shape[2])
        return out.sum(axis=2, dtype=np.float64)
