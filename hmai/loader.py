"""Keep MAGI-2's expert weights in page-locked RAM and copy them to the GPU before they are needed.

The experts are 218 GiB of the 227 GiB model. A ring of GPU slots always holds the next ones in execution order, so the copies
overlap attention and the dense layers, and the GPU never waits for weights once a step needs more time than its copies
(about 4.2 s per step over PCIe 5.0 x16). Everything else stays in VRAM between steps."""
import logging
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Lock

import torch
from safetensors import safe_open

from ..backend import magi2 as m, stream as st, weights as w
from . import dense, kernels as kn
from .attention import attend

log = logging.getLogger(__name__)
GIB = 1 << 30
LAYER = 6 * GIB + 72 * (1 << 20)  # one layer's experts with their scales
DENSE = 8.6 * GIB                 # all other weights
BATCH = 128                       # experts per slot
SLOT = LAYER // 32


def free_ram():
    """Bytes that can still be page-locked. File cache counts as free, because the kernel drops it on demand."""
    import psutil
    free = psutil.virtual_memory().available
    try:
        g = Path("/sys/fs/cgroup"); stat = dict(x.split() for x in (g / "memory.stat").read_text().splitlines())
        free = min(free, int((g / "memory.max").read_text()) - int((g / "memory.current").read_text()) + int(stat["file"]))
    except (OSError, ValueError):  # no limit, or not a cgroup v2 container
        pass
    return free


def plan(tokens, device, session=None, *, ram_gib=None, vram_gib=None):
    """Budgets for the experts. RAM comes first, because it survives between runs. Then VRAM. The rest is read from disk in every step."""
    kept = len(session.ram) * LAYER if session else 0
    ram = free_ram() + kept - 16 * GIB
    vram = w._cuda_headroom(torch.device(device)) - DENSE - 32 * SLOT - (4 + tokens * .00015) * GIB
    ram, vram = (max(0, min(have, have if want is None else want * GIB)) for have, want in ((ram, ram_gib), (vram, vram_gib)))
    n_ram = min(36, int(ram // LAYER)); n_vram = min(36 - n_ram, int(vram // LAYER))
    log.info("MAGI-2 experts: %d layers in RAM, %d in VRAM, %d read from disk in every step", n_ram, n_vram, 36 - n_ram - n_vram)
    return w.Swap(BATCH, 4096, True, True, n_ram * LAYER / GIB, n_vram * LAYER / GIB)


class Block:
    """One layer's four expert tensors, read straight from the checkpoint into one page-locked buffer."""

    def __init__(self, size):
        self.buf = mmap.mmap(-1, size)
        try:
            self.buf.madvise(mmap.MADV_HUGEPAGE)  # faster to fault in and to lock
        except (AttributeError, OSError):
            pass
        self.view = torch.frombuffer(self.buf, dtype=torch.uint8)
        self.locked = False

    def read(self, path, specs):
        """specs: [(file offset, bytes, dtype, shape)] -> tensors in this buffer."""
        jobs, out, at = [], [], 0
        for start, size, dtype, shape in specs:
            jobs += [(start + o, at + o, min(1 << 26, size - o)) for o in range(0, size, 1 << 26)]
            out.append(self.view[at:at + size].view(dtype).view(shape))
            at += size
        mem, fd = memoryview(self.buf), os.open(path, os.O_RDONLY)

        def job(j):
            src, dst, n = j
            while n:
                got = os.preadv(fd, [mem[dst:dst + n]], src)
                if got <= 0:
                    raise OSError(f"{path} ended early")
                src, dst, n = src + got, dst + got, n - got
        try:
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(job, jobs))
        finally:
            os.close(fd); mem.release()
        if not self.locked:
            err = torch.cuda.cudart().cudaHostRegister(self.view.data_ptr(), len(self.view), 0)
            if int(err):
                raise MemoryError(f"CUDA could not lock {len(self.view) / GIB:.1f} GiB of RAM (error {int(err)}). Lower the RAM limit.")
            self.locked = True
        return out

    def free(self):
        if self.locked:
            torch.cuda.cudart().cudaHostUnregister(self.view.data_ptr()); self.locked = False
        self.view = None  # the mapping goes away with its last tensor


def bank_specs(path, i):
    s = os.stat(path); offsets = w._tensor_offsets(str(path), s.st_size, s.st_mtime_ns)
    out = []
    for name, dtype, shape in (("W_gate_up.weight", torch.int8, (4096, 4096, 256)), ("W_gate_up.weight_scale", torch.float32, (4096, 4096)),
                               ("W_down.weight", torch.int8, (4096, 512, 1024)), ("W_down.weight_scale", torch.float32, (4096, 512))):
        a, b = offsets[f"block.layers.{i}.mlp.moe_mlp.{name}"]
        out.append((a, b - a, dtype, shape))
    return out


class Session:
    """Expert weights that stay in RAM between runs. Keep one per loaded model and call release() to free the RAM."""

    def __init__(self):
        self._lock, self.key, self.ram = Lock(), None, {}

    def retained_gib(self, device=None):
        return len(self.ram) * LAYER / GIB, 0

    def retained_budget(self, device=None):
        return None

    def load(self, path, i):
        """Layer i's tensors in page-locked RAM."""
        if i not in self.ram:
            specs = bank_specs(path, i); block = Block(sum(s[1] for s in specs))
            self.ram[i] = block, block.read(path, specs)
        return self.ram[i][1]

    def release(self):
        for block, parts in self.ram.values():
            parts.clear(); block.free()
        self.ram.clear(); self.key = None

    @contextmanager
    def open(self, root, swap, device, on_layer, interrupt, cfg, *, files):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("This MAGI-2 model is in use by another sampler")
        try:
            key = [(str(f), os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files]
            if key != self.key:
                self.release(); self.key = key
            model = Model(self, root, swap, device, on_layer, interrupt, cfg, files=files)
            try:
                yield model
            finally:
                model.close()
        finally:
            self._lock.release()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class Ring:
    """GPU slots that always hold the next expert batches in execution order, across layers and across steps.

    The main thread queues everything. CUDA events order the copy stream and the compute stream."""

    def __init__(self, src, dev, slots):
        self.dev, self.src, self.copy = dev, src, torch.cuda.Stream(dev)
        self.order = [(l, b) for l in sorted(src) for b in range(4096 // BATCH)]
        self.n = min(slots, len(self.order)); first = src[self.order[0][0]]
        self.slot = [[torch.empty((BATCH, *t.shape[1:]), dtype=t.dtype, device=dev) for t in first] for _ in range(self.n)]
        # The slots are recycled memory: queued work may still use its old contents, and the copy stream does not wait for that.
        torch.cuda.synchronize(dev)
        self.ready, self.head, self.tail = [None] * self.n, 0, 0
        for _ in range(self.n):
            self.fill(None)

    def fill(self, used):
        k = self.tail % self.n
        l, b = self.order[self.tail % len(self.order)]
        with torch.cuda.stream(self.copy):
            if used is not None:
                self.copy.wait_event(used)
            for d, s in zip(self.slot[k], self.src[l]):
                d.copy_(s[b * BATCH:(b + 1) * BATCH], non_blocking=True)
            self.ready[k] = self.copy.record_event()
        self.tail += 1

    def reader(self, layer):
        return RingReader(self, layer)


class RingReader:
    pool = None  # nothing to throttle: slots are reused in order through events

    def __init__(self, ring, layer):
        self.r, self.layer = ring, layer

    def batches(self, spans):
        r, main = self.r, torch.cuda.current_stream(self.r.dev)
        want = {lo // BATCH for lo, _ in spans}
        for b in range(4096 // BATCH):
            k = r.head % r.n
            if r.order[r.head % len(r.order)] != (self.layer, b):
                raise RuntimeError("The MAGI-2 weight ring lost its place")
            if b in want:
                main.wait_event(r.ready[k])
                yield r.slot[k][:2], r.slot[k][2:]
            r.head += 1
            r.fill(main.record_event())  # everything that reads this slot is queued before this point


class Direct:
    """Batches straight from tensors in VRAM or page-locked RAM."""
    pool = None

    def __init__(self, parts, dev):
        self.parts, self.dev = parts, dev

    def batches(self, spans):
        for lo, hi in spans:
            p = [t[lo:hi].to(self.dev, non_blocking=True) for t in self.parts]
            yield p[:2], p[2:]


class Model(st.StreamingTransformer):
    def __init__(self, session, root, swap, device, on_layer, interrupt, cfg, *, files, slots=32):
        super().__init__(root, replace(swap, ram_cache_gb=0, vram_cache_gb=0, experts_per_batch=BATCH), device, on_layer, interrupt, cfg, files=files)
        self.session, self.slots, self.layers, self.ring, self.pending = session, slots, {}, None, {}
        self.eng = kn.Fused(mode="int8", predecode=True, half=True, rows=65536, fused_route=True)
        self.dense = dense.Glue(keep16=("split",)); self.dense.st = st
        self.core = attend(m.attention_with_sinks)
        n_ram, n_vram = (round(x * GIB / LAYER) for x in (swap.ram_cache_gb, swap.vram_cache_gb))
        moe = [i for i in range(self.cfg.num_layers) if self._is_moe(i)]
        spread = lambda n, of: {of[int((j + .5) * len(of) / n)] for j in range(n)} if n else set()
        self.in_ram = spread(min(n_ram, len(moe)), moe)
        rest = [i for i in moe if i not in self.in_ram]
        self.in_vram = spread(min(n_vram, len(rest)), rest)
        for i in [i for i in session.ram if i not in self.in_ram]:  # a smaller limit than last time
            block, parts = session.ram.pop(i); parts.clear(); block.free()
        self.loader = ThreadPoolExecutor(1)
        for i in sorted(self.in_ram - set(session.ram)):
            self.pending[i] = self.loader.submit(session.load, files[i + 1], i)
        if self.in_ram and not self.pending:
            self._arm()

    def _is_moe(self, i):
        s = os.stat(self.files[i + 1])
        return f"block.layers.{i}.mlp.moe_mlp.W_down.weight" in w._tensor_offsets(str(self.files[i + 1]), s.st_size, s.st_mtime_ns)

    def _arm(self):
        self.ring = Ring({i: self.session.ram[i][1] for i in self.in_ram}, self._device, self.slots)

    def close(self):
        for f in self.pending.values():
            f.cancel()
        self.loader.shutdown(wait=True)
        torch.cuda.synchronize(self._device)
        self.layers.clear(); self.ring = None; self.eng = self.dense = None
        super().close()
        torch.cuda.empty_cache()

    def _load_layer(self, i, path):
        with safe_open(path, framework="pt", device="cpu") as f:
            with torch.device("meta"):
                layer = m.TransformerLayer(self.cfg, i)
            st._load(f, layer, f"block.layers.{i}.", self._device, None, source=path)
        for mod in layer.modules():
            if isinstance(mod, st.Projector):
                mod.matrix.parts = [p.to(self._device) for p in mod.matrix.parts]
        if i in self.in_vram:
            specs = bank_specs(path, i); block = Block(sum(s[1] for s in specs))
            self._put(layer, [p.to(self._device) for p in block.read(path, specs)]); block.free()
        elif i in self.in_ram:
            job = self.pending.pop(i, None)
            self._put(layer, job.result() if job else self.session.ram[i][1])
        self.layers[i] = layer
        return layer

    @staticmethod
    def _put(layer, parts):
        moe = layer.mlp.moe_mlp
        moe.source_W_gate_up.parts, moe.source_W_down.parts = parts[:2], parts[2:]

    def _run_layers(self, hidden, rope, ctx):
        for i, path in enumerate(self.files[1:]):
            layer = self.layers.get(i) or self._load_layer(i, path)
            s = hidden.view(len(hidden), layer.n, -1)
            for attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
                self.interrupt()
                post, res, x = self.dense.branch_inputs(branch, s, ctx.sizes)
                out = self.dense.attention(layer.attention, x, rope, ctx, self.options, self.core) if attn else self._mlp(i, layer.mlp, x, ctx)
                del x
                if not st.fast_mhc_post(s, out, post, res):
                    raise RuntimeError("MAGI-2 needs Triton for its residual kernel")
                del out, res, post
            self.on_layer()
        if self.ring is None and self.in_ram:
            self._arm()

    def _mlp(self, i, module, x, ctx):
        def routed(moe, src, job):
            args = self.eng, moe, self.options, self.interrupt
            if i in self.in_ram and self.ring is not None:
                return kn.finish(*args, self.ring.reader(i), job, torch.empty_like(src))
            gate, down = moe.source_W_gate_up, moe.source_W_down
            if i in self.in_ram or i in self.in_vram:
                return kn.finish(*args, Direct([*gate.parts, *down.parts], x.device), job, torch.empty_like(src))
            with st.BankReader(gate, down, x.device, True, staging=self._staging) as reader:
                return kn.finish(*args, reader, job, torch.empty_like(src))
        return self.dense.mlp(self.eng, routed, module, x, ctx)
