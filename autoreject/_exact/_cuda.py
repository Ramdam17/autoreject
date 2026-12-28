"""Exact cross-validated loss on an NVIDIA GPU, with CuPy.

The computation is in double precision, like on the host.
"""
# License: BSD-3-Clause

import sys

import cupy as cp
import numpy as np

from . import _gpu, _gpu_pruning
from ._common import check_data
from ._gpu import RANK_BLOCK

_MAX_GROUP = 512  # time points swept by one block of threads, at most
_SUM_SLOTS = 64  # epochs whose sums wait in shared memory before being added
_cache = dict()
dtype = np.float64

_HEADER = r"""
typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
#define LONG long
#define KERNEL extern "C" __global__
#define IN(T) const T*
#define OUT(T) T*
#define PARAM(T) const T
#define BUF(i)
#define GRID
#define THREAD ((long)blockIdx.x * blockDim.x + threadIdx.x)
"""

_THRESH_KERNELS = r"""
struct Real4 { REAL x, y, z, w; };

// Rank of every epoch at every (channel, time), by counting. Ties go to the first one
// in peak-to-peak order. One thread per (channel, block of epochs, time).
extern "C" __global__ void rank_epochs(
    const REAL* __restrict__ x,  // (C, n, T), epochs by ascending peak-to-peak
    unsigned short* rank,        // (C, n, T)
    REAL* sorted,                // (C, n, T), by value
    int n, int C, int T)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int blocks = (n + RANK_BLOCK - 1) / RANK_BLOCK;
    if (id >= (long)C * blocks * T) return;
    const int t = id % T, first = (id / T) % blocks * RANK_BLOCK;
    const long base = id / T / blocks * n * T + t;
    const int count = min(RANK_BLOCK, n - first);
    REAL v[RANK_BLOCK];
    int k[RANK_BLOCK];
    for (int i = 0; i < count; ++i) {
        v[i] = x[base + (long)(first + i) * T];
        k[i] = 0;
    }
    for (int j = 0; j < n; ++j) {
        const REAL w = x[base + (long)j * T];
        for (int i = 0; i < count; ++i)
            k[i] += (w < v[i] || (w == v[i] && j < first + i));
    }
    for (int i = 0; i < count; ++i) {
        rank[base + (long)(first + i) * T] = k[i];
        sorted[base + (long)k[i] * T] = v[i];
    }
}

// Sum over b, the kept test epochs above the median: depends on p and a through
// d = p - a only. One thread per (median rank, u, d).
extern "C" __global__ void constants_upper(
    const REAL* __restrict__ law, const int* __restrict__ lim, Real4* up,
    const int* __restrict__ ranks, const int* __restrict__ pop_of,
    const long* __restrict__ off_up, int n, int h, int nd, int nu, int R)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)nd * nu * R) return;
    const int d = id % nd, u = id / nd % nu, i = id / nd / nu;
    const int r = ranks[i], above = n - 1 - r;
    if (d > r || u > above) return;
    const long row = (long)pop_of[above] * n + u;
    const REAL* pr = law + row * (h + 1);
    Real4 s = {0, 0, 0, 0};
    for (int b = lim[2 * row]; b <= lim[2 * row + 1]; ++b) {
        const REAL k = u - b, train = d + k;
        if (train == 0) continue;
        const REAL y = pr[b] / (train * train);
        s.x += y;
        s.y += k * y;
        s.z += k * k * y;
        if (u) s.w += REAL(b) * k / REAL(u) * y;
    }
    up[off_up[i] + (long)u * (r + 1) + d] = s;
}

// Sum over a, the kept test epochs below the median. One thread per (rank, u, p).
extern "C" __global__ void constants_lower(
    const REAL* __restrict__ law, const int* __restrict__ lim,
    const Real4* __restrict__ up, const int* __restrict__ ranks,
    const int* __restrict__ pop_of, const long* __restrict__ off_up,
    REAL* tab, const long* __restrict__ off_tab, int n, int h, int nd, int nu, int R)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)nd * nu * R) return;
    const int p = id % nd, u = id / nd % nu, i = id / nd / nu;
    const int r = ranks[i], above = n - 1 - r;
    if (p > r || u > above) return;
    const long row = (long)pop_of[r] * n + p;
    const REAL* pr = law + row * (h + 1);
    const Real4* f = up + off_up[i] + (long)u * (r + 1);
    REAL c[5] = {0, 0, 0, 0, 0};
    for (int a = lim[2 * row]; a <= lim[2 * row + 1]; ++a) {
        const REAL d = p - a, y = pr[a];
        const Real4 e = f[p - a];
        c[0] += y * d * d * e.x;
        c[1] += y * d * e.y;
        c[2] += y * e.z;
        if (p) c[3] += y * REAL(a) * d / REAL(p) * e.x;
        c[4] += y * e.w;
    }
    const int total = p + u, p0 = max(0, total - above), width = min(r, above) + 1;
    REAL* out = tab + off_tab[i] + ((long)total * width + p - p0) * 5;
    for (int j = 0; j < 5; ++j) out[j] = c[j];
}

// Expected square of every candidate, summed over time points and over the median ranks
// of one thread. One thread block per (block of ranks, channel, block of time points).
extern "C" __global__ void sweep(
    const REAL* __restrict__ x, const unsigned short* __restrict__ rank,
    const REAL* __restrict__ sorted, const REAL* __restrict__ tab,
    const long* __restrict__ off_tab, const int* __restrict__ ranks, REAL* out,
    const REAL* __restrict__ weight, int n, int C, int T, int R, int B)
{
    extern __shared__ REAL part[];  // (warps, SUM_SLOTS)
    const int thread = threadIdx.x, warp = thread >> 5, warps = blockDim.x / 32;
    const long gid = blockIdx.x;
    const int c = gid / B % C, first = gid / B / C * N_RANKS;
    const int t = gid % B * blockDim.x + thread;
    const bool active = t < T;
    const long base = (long)c * n * T + (active ? t : 0);
    // running mean and sum of squares, relative to the median, on both sides
    REAL med[N_RANKS], mp[N_RANKS], sp[N_RANKS], mu[N_RANKS], su[N_RANKS], w[N_RANKS];
    int r[N_RANKS], np[N_RANKS], seen[N_RANKS];
    const REAL* table[N_RANKS];
    for (int i = 0; i < N_RANKS; ++i) {
        const bool valid = first + i < R;
        const int j = valid ? first + i : first;
        r[i] = ranks[j];
        w[i] = valid ? weight[j] : REAL(0);
        table[i] = tab + off_tab[j];
        med[i] = sorted[base + (long)r[i] * T];
        mp[i] = sp[i] = mu[i] = su[i] = 0;
        np[i] = seen[i] = 0;
    }
    for (int g = 0; g < n; ++g) {
        REAL sq = 0;
        if (active) {
            const REAL y = x[base + (long)g * T];
            const int k = rank[base + (long)g * T];
            for (int i = 0; i < N_RANKS; ++i) {
                const REAL v = y - med[i];
                if (k < r[i]) {
                    np[i] += 1;
                    const REAL e = v - mp[i];
                    mp[i] += e / REAL(np[i]);
                    sp[i] += e * (v - mp[i]);
                } else if (k == r[i]) {
                    seen[i] = 1;  // the median epoch is never in the train set
                }
                const int total = g + 1 - seen[i], p = np[i], u = total - p;
                if (k > r[i]) {
                    const REAL e = v - mu[i];
                    mu[i] += e / REAL(u);
                    su[i] += e * (v - mu[i]);
                }
                const int above = n - 1 - r[i], width = min(r[i], above) + 1;
                const int p0 = max(0, total - above);
                const REAL* z = table[i] + ((long)total * width + p - p0) * 5;
                REAL s = z[0] * mp[i] * mp[i] + REAL(2) * z[1] * mp[i] * mu[i]
                         + z[2] * mu[i] * mu[i];
                if (p > 1) s += z[3] * sp[i] / REAL(p - 1);
                if (u > 1) s += z[4] * su[i] / REAL(u - 1);
                sq += w[i] * s;
            }
        }
        for (int o = 16; o; o >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, o);
        const int slot = g % SUM_SLOTS;
        if ((thread & 31) == 0) part[warp * SUM_SLOTS + slot] = sq;
        if (slot == SUM_SLOTS - 1 || g == n - 1) {
            __syncthreads();
            for (int j = thread; j <= slot; j += blockDim.x) {
                REAL s = 0;
                for (int i = 0; i < warps; ++i) s += part[i * SUM_SLOTS + j];
                out[gid * n + g - slot + j] = s;
            }
            __syncthreads();
        }
    }
}
"""


def check_device():
    """Raise an error if there is no GPU."""
    try:
        n_devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError('No GPU that supports CUDA was found.') from exc
    if n_devices == 0:
        raise RuntimeError('No GPU that supports CUDA was found.')


def _get_kernel(name):
    """Get a kernel, compiled once per process."""
    if not _cache:
        options = ('-std=c++17', '-DREAL=double',
                   '-DN_RANKS=%d' % ThreshSums.ranks_per_thread,
                   '-DRANK_BLOCK=%d' % RANK_BLOCK,
                   '-DSUM_SLOTS=%d' % _SUM_SLOTS)
        header = _HEADER + ''.join(
            '#define %s %s\n' % item
            for item in _gpu_pruning.macros(dtype).items())
        _cache['module'] = cp.RawModule(
            code=(header + _THRESH_KERNELS + _gpu.CONSENSUS_KERNELS +
                  _gpu_pruning.KERNELS),
            options=options)
    return _cache['module'].get_function(name)


def _run(name, n_threads, *args):
    """Run a kernel that has no shared memory."""
    args = [np.int32(arg) if isinstance(arg, (int, np.integer)) else arg
            for arg in args]
    _get_kernel(name)((-(-n_threads // 256),), (256,), tuple(args))


def _memory():
    """Get how many bytes can still be used on the GPU."""
    return _gpu.usable(cp.cuda.Device().mem_info[0])


def _release():
    """Give back the memory that CuPy keeps for later."""
    cp.get_default_memory_pool().free_all_blocks()


# What _gpu_pruning needs
memory, release = _memory, _release


def shared(shape):
    """Get a host array to fill, twice: the GPU has its own memory."""
    array = np.empty(shape, dtype)
    return array, array


def filled(x):
    """Copy to the GPU what the host has filled."""
    return cp.asarray(x)


def empty(shape, kind):
    """Get an array of the GPU."""
    return cp.empty(shape, kind)


def send(values, kind=dtype):
    """Copy an array to the GPU."""
    return cp.asarray(np.asarray(values, dtype=kind, order='C'))


def size(x):
    """Get the number of values of an array of the GPU."""
    return x.size


def sum_times(x, shape):
    """Get the sums over the last axis, on the host."""
    return cp.asnumpy(x.reshape(shape).sum(axis=-1))


def run(name, n_threads, *args):
    """Run a kernel on arrays, packed parameters, and numbers."""
    args = [_unpack(arg) if isinstance(arg, bytes) else
            arg[()] if isinstance(arg, np.ndarray) and not arg.ndim else arg
            for arg in args]
    _run(name, n_threads, *args)


def _unpack(params):
    """Get packed parameters as a value that CuPy can pass to a kernel."""
    return np.frombuffer(params, [('values', np.uint32, 8)])[0]


class ThreshSums(_gpu.BaseThreshSums):
    """Sums of expected squares of all thresholds, see _gpu.BaseThreshSums."""

    lim_dtype = pop_dtype = np.int32
    memory, release = staticmethod(_memory), staticmethod(_release)

    def _array(self, shape, dtype):
        return np.empty(shape, dtype)

    def start(self):
        n_ch, n, n_t = self.shape
        self.x, self.law, self.lim, self.pop_of = map(
            cp.asarray, (self.x, self.law, self.lim, self.pop_of))
        self.rank = cp.empty(self.shape, cp.uint16)
        self.by_value = cp.empty(self.shape, self.dtype)
        _run('rank_epochs', n_ch * -(-n // RANK_BLOCK) * n_t,
             self.x, self.rank, self.by_value, n, n_ch, n_t)

    def sums(self, ranks, weights, table_sizes, upper_sizes):
        n_ch, n, n_t = self.shape
        table = cp.empty(int(table_sizes.sum()), self.dtype)
        upper = cp.empty(int(upper_sizes.sum()), self.dtype)
        table_at = cp.asarray(np.cumsum(table_sizes) - table_sizes)
        # the first step is made of vectors of four values
        upper_at = cp.asarray((np.cumsum(upper_sizes) - upper_sizes) // 4)
        weights = cp.asarray(weights)
        shape = (int(ranks.max()) + 1, n - int(ranks.min()), len(ranks))
        ranks = cp.asarray(ranks.astype(np.int32))
        args = (self.law, self.lim, upper, ranks, self.pop_of, upper_at)
        n_threads = shape[0] * shape[1] * shape[2]
        _run('constants_upper', n_threads, *args, n, self.h, *shape)
        _run('constants_lower', n_threads, *args, table, table_at, n, self.h,
             *shape)
        sweep = _get_kernel('sweep')
        group = min(_MAX_GROUP, -(-n_t // 32) * 32,
                    sweep.max_threads_per_block // 32 * 32)
        n_blocks = -(-shape[2] // self.ranks_per_thread)
        n_groups = -(-n_t // group)
        out = cp.empty((n_blocks, n_ch, n_groups, n), self.dtype)
        sweep((n_blocks * n_ch * n_groups,), (group,),
              (self.x, self.rank, self.by_value, table, table_at, ranks, out,
               weights, *map(np.int32, (n, n_ch, n_t, shape[2], n_groups))),
              shared_mem=group // 32 * _SUM_SLOTS * out.itemsize)
        return cp.asnumpy(out.sum(axis=(0, 2)))


def thresh_loss(X, m=None, n_jobs=1):
    """Get the exact loss of the thresholds, see the numba version."""
    X, m = check_data(X, m)
    if len(X) >= _gpu.MIN_PRUNED:
        return _gpu.pruned_thresh_loss(X, m, n_jobs, sys.modules[__name__])
    return _gpu.thresh_loss(X, m, n_jobs, ThreshSums)


class ConsensusLoss(_gpu.GpuConsensusLoss):
    """Exact loss of sets of kept epochs, on an NVIDIA GPU."""

    memory, release = staticmethod(_memory), staticmethod(_release)

    def _load(self):
        self.table = cp.asarray(self.tab)
        self.keep = cp.asarray(self.sets.astype(np.uint8))

    def _send(self, X, channels):
        """Get the centered and scaled data of some channels on the GPU."""
        out = np.empty((self.n, channels.stop - channels.start, self.shape[2]))
        self._scaled(X, channels, out)
        return cp.asarray(out)

    def _params(self, n_coord, idx=None):
        return _unpack(super()._params(n_coord, idx))

    def _sort(self, channels):
        x = self._send(self.X, channels)
        n_coord = x[0].size
        order = cp.empty((self.n, n_coord), cp.uint16)
        by_value = cp.empty((self.n, n_coord))
        _run('order_epochs', n_coord * -(-self.n // RANK_BLOCK),
             x, order, by_value, self._params(n_coord))
        return order, by_value

    def _sums(self, epochs, channels, X_interp):
        z = self._send(X_interp, channels)
        n_coord = z[0].size
        above = cp.empty((2, len(self.ranks), n_coord))
        out = cp.empty((len(self.sets), n_coord))
        for idx in range(len(self.sets)):
            _run('consensus', n_coord, z, *epochs, self._params(n_coord, idx),
                 self.keep[idx], self.table, above, out[idx])
        return cp.asnumpy(out.reshape(len(out), -1, self.shape[2]).sum(axis=2))
