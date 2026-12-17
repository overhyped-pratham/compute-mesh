# Calibration Run Log

## Source
Values in `calib_run1.csv`, `calib_run2.csv`, and `calib_run3.csv` encode the Colab Tesla T4 + 2-thread CPU measurements documented in PRD Section 9.1:
- Pinned H2D bandwidth: 11–12 GB/s (median 11.5 GB/s)
- Pinned D2H bandwidth: ~13 GB/s (median 13.0 GB/s)
- Pageable H2D bandwidth: ~4.8 GB/s (median 4.80 GB/s)
- Matmul 2048x2048: CPU fp32 63.8 ms (2 threads), GPU fp32 3.4 ms, GPU fp16 0.76 ms
- Offload 1024x1024 (copy + compute + copy back): 1.33 ms vs 0.36 ms GPU compute alone

## Honest Labelling Policy
- Every device parameter in `data/specs/devices.json` carries a `measured` or `spec` tag.
- CPU results always report the 2-thread baseline alongside a `cpu_doubled` sensitivity check.
- No NPU hardware is modelled as measured; NPU is out of scope per PRD Section 3.
