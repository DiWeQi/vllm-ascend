"""B1 single-NPU diagnostic. No transformer, collectives or expert copies."""

import json
import os
import statistics
import time
import traceback

import torch
import torch_npu  # noqa: F401

torch.npu.set_device(0)
s = torch.npu.Stream()
dma = torch.npu.Stream()
x = torch.ones(64, dtype=torch.int64, device="npu")
ids = torch.arange(6, dtype=torch.int64, device="npu")
groups = torch.empty((43, 64), dtype=torch.int64, device="cpu", pin_memory=True)
topk = torch.empty((43, 6), dtype=torch.int64, device="cpu", pin_memory=True)
calls = []


def callback(payload):
    try:
        layer, sync = payload
        if sync:
            torch.npu.set_device(0)
            with torch.inference_mode(), torch.npu.stream(dma):
                assert groups[layer, 0].item() == 1 and topk[layer, 5].item() == 5
                dma.synchronize()
        calls.append(layer)
    except BaseException:
        traceback.print_exc()
        os._exit(1)


def bench(mode):
    with torch.npu.stream(s):
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            for i in range(43):
                groups[i].copy_(x, non_blocking=True)
                topk[i].copy_(ids, non_blocking=True)
                if mode != "d2h":
                    torch.npu._launch_host_func(s, callback, (i, mode == "sync"))
        times = []
        for j in range(24):
            calls.clear()
            t = time.perf_counter_ns()
            g.replay()
            s.synchronize()
            times.append((time.perf_counter_ns() - t) / 1e6)
            if mode != "d2h":
                assert calls == list(range(43))
        return dict(median_ms=statistics.median(times[4:]), samples_ms=times[4:])


torch.npu.synchronize()
torch.npu._subscribe_report(s)
try:
    for mode in ["d2h", "callback", "sync"]:
        print(json.dumps({mode: bench(mode)}), flush=True)
finally:
    torch.npu.synchronize()
    torch.npu._unsubscribe_report(s)
