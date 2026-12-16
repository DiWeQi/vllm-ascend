"""Confirm A2 graph replay observes new routes and waits for the host copy."""

import os
import traceback

import acl
import torch
import torch_npu  # noqa: F401

torch.npu.set_device(0)
stream = torch.npu.Stream()
dma = torch.npu.Stream()
seen = []
rows = torch.arange(8, dtype=torch.int32, device="cpu").pin_memory()
control = torch.zeros(1, dtype=torch.int32, device="npu")
pinned = torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True)
slab = torch.zeros(1, dtype=torch.int32, device="npu")


def select(_):
    try:
        i = int(pinned[0])
        torch.npu.set_device(0)
        with torch.npu.stream(dma):
            assert 0 <= i < len(rows)
            status = acl.rt.memcpy_async(slab.data_ptr(), 4, rows.data_ptr() + 4 * i, 4, 1, dma.npu_stream)
            if status:
                raise RuntimeError(status)
            dma.synchronize()
            seen.append(i)
    except BaseException:
        traceback.print_exc()
        os._exit(1)


torch.npu.synchronize()
torch.npu._subscribe_report(stream)
try:
    with torch.npu.stream(stream):
        out = slab + 1
        stream.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            pinned.copy_(control, non_blocking=True)
            torch.npu._launch_host_func(stream, select, 0)
            out = slab + 1
        for i in (2, 7, 1, 0):
            control.fill_(i)
            g.replay()
            stream.synchronize()
            print(i, seen, out.item(), flush=True)
            assert seen[-1] == i and out.item() == i + 1
finally:
    torch.npu.synchronize()
    torch.npu._unsubscribe_report(stream)
print("P4 probe OK")
