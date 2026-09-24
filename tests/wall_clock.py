#deployment-realistic wrapper: fp16 autocast + compiled modules.
import time, torch
import train as T
from model import StreamingNet, block_flow

dev = torch.device("cuda")
core_fn, state_ch, size, _ = T.load_core("dpt-large", device=dev)
model = StreamingNet(core_fn, state_ch, size, up_base=64).to(dev).eval()

# compile the wrapper modules
model.gate = torch.compile(model.gate, dynamic=False)
model.updater = torch.compile(model.updater, dynamic=False)

x, f_prev = torch.rand(2, 1, 3, size, size, device=dev)
g_ref = torch.rand(1, state_ch, size, size, device=dev)
acc = torch.zeros(1, 2, size, size, device=dev)
drift = torch.zeros(1, device=dev)

def timeit(fn, n=50, warmup=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3

t_core = timeit(lambda: model.run_core(x))

def cues():                      # block flow + gate
    with torch.autocast("cuda", dtype=torch.float16):
        flow, conf = block_flow(f_prev, x)
        z = (x - f_prev).abs()
        r = model.gate(model.gate_in(z, flow, acc, conf, drift))
    return r

def p_body():                    # + warp + updater (P-frames only)
    with torch.autocast("cuda", dtype=torch.float16):
        flow, conf = block_flow(f_prev, x)
        z = (x - f_prev).abs()
        r = model.gate(model.gate_in(z, flow, acc, conf, drift))
        g = model.warp(g_ref, acc + flow)
        d, M = model.updater(z, g)
    return r, d, M

t_cues = timeit(cues); t_p = timeit(p_body)
print(f"core {t_core:.1f} ms | cues {t_cues:.1f} ms | full P-frame {t_p:.1f} ms "
      f"| {100*t_p/t_core:.1f}% of a core call")