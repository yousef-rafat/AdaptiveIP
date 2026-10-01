import time, torch
import train as T
from model import StreamingNet, block_flow

dev = torch.device("cuda")
def timeit(fn, n=50, warmup=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3

for name in ["dpt-large", "segformer-b5"]:
    core_fn, state_ch, size, _ = T.load_core(name, device=dev)
    model = StreamingNet(core_fn, state_ch, size, up_base=64).to(dev).eval()

    gate_c = torch.compile(model.gate,   dynamic=False)
    up_c   = torch.compile(model.updater, dynamic=False)

    f_cur  = torch.rand(1, 3, size, size, device=dev)
    f_prev = torch.rand(1, 3, size, size, device=dev)
    g_ref  = torch.rand(1, state_ch, size, size, device=dev)
    acc    = torch.zeros(1, 2, size, size, device=dev)
    drift  = torch.zeros(1, device=dev)

    def core():
        with torch.autocast("cuda", dtype=torch.float16):
            return model.run_core(f_cur)

    def cues_free():                     # block flow + codec criterion
        flow, conf = block_flow(f_prev, f_cur)
        mcr = (model.warp(f_prev, flow) - f_cur).abs().mean()
        return mcr

    def p_free():                        # full P-frame: NO gate, NO updater
        flow, conf = block_flow(f_prev, f_cur)
        mcr = (model.warp(f_prev, flow) - f_cur).abs().mean()
        g = model.warp(g_ref, acc + flow)
        return g

    # ---- learned path (reference; Table 2 methodology) ------------------
    def cues_learned():
        flow, conf = block_flow(f_prev, f_cur)
        z = (f_cur - f_prev).abs()
        with torch.autocast("cuda", dtype=torch.float16):
            r = gate_c(model.gate_in(z, flow, acc, conf, drift))
        return r

    def p_learned():
        flow, conf = block_flow(f_prev, f_cur)
        z = (f_cur - f_prev).abs()
        with torch.autocast("cuda", dtype=torch.float16):
            r = gate_c(model.gate_in(z, flow, acc, conf, drift))
            g = model.warp(g_ref, acc + flow)
            d, M = up_c(z, g)
        return g

    t_core = timeit(core)
    t_cf, t_pf = timeit(cues_free), timeit(p_free)
    t_cl, t_pl = timeit(cues_learned), timeit(p_learned)
    print(f"\n{name} @ {size}^2, {state_ch}ch:")
    print(f"  core                    : {t_core:5.1f} ms")
    print(f"  TRAINING-FREE   cues    : {t_cf:5.1f} ms | P-frame {t_pf:5.1f} ms"
          f" ({100*t_pf/t_core:.0f}% of a core call)")
    print(f"  learned         cues    : {t_cl:5.1f} ms | P-frame {t_pl:5.1f} ms"
          f" ({100*t_pl/t_core:.0f}% of a core call)")
    print(f"  updater share of P-frame: {t_pl - t_pf:.1f} ms "
          f"-> warp-only saves {100*(t_pl-t_pf)/max(t_pl,1e-9):.0f}% of the P-frame")
