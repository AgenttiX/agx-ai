"""Check read_rows and read_rows_start of qwen4_ops.cpp (the PLE's n-gram rows) against slices of a file, and the time.

Run it in the image (README.md): python3 test_read_rows.py /path/to/_C_frame_qwen4.abi3.so
"""

import os
import sys
import tempfile
import time

import torch  # pyrefly: ignore[missing-import]

ROW = 256


def main() -> None:
    """Random rows of a 64 MiB file of random bytes, then 18432 rows (a 1152-token chunk) from the page cache."""
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    data = torch.randint(0, 256, (64 << 20,), dtype=torch.uint8)
    with tempfile.NamedTemporaryFile() as f:
        f.write(data.numpy().tobytes())
        f.flush()
        fd = os.open(f.name, os.O_RDONLY)
        for n in (1, 16, 18432):
            offsets = torch.randint(0, data.numel() // ROW, (n,)) * ROW
            rows = torch.ops.frame_qwen4.read_rows(fd, offsets, ROW)
            expected = data[(offsets.unsqueeze(1) + torch.arange(ROW)).flatten()].view(n, ROW)
            print(f"{n} rows: equal {torch.equal(rows, expected)}")
            assert torch.equal(rows, expected)
            # In the background (the offsets' tensor dropped before the reads run), then waited for
            later, ticket = torch.ops.frame_qwen4.read_rows_start(fd, offsets.clone(), ROW)
            torch.ops.frame_qwen4.read_rows_wait(ticket)
            print(f"{n} rows, read_rows_start: equal {torch.equal(later, expected)}")
            assert torch.equal(later, expected)
        start = time.time()
        torch.ops.frame_qwen4.read_rows(fd, offsets, ROW)
        print(f"18432 cached rows: {(time.time() - start) * 1e3:.1f} ms")
        os.close(fd)


if __name__ == "__main__":
    main()
