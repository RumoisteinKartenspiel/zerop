# zerop v2 build used for the frontier comparison (gpu-m1)

- Source: https://github.com/ronboger/zerop.git, upstream/main b369db8 (2026-12-17 03:51 UTC; "zerop v2.0.0" = 8533a51 + 4 fixes), tag v2 fetched.
- Clone: ~/zerop_v2 (checkout b369db8, detached). Nothing modified.
- Build: PATH=/usr/bin:/bin; ~/frontier_testbed/env/bin/cmake -S . -B build -DZEROP_WITH_TMALIGN=OFF -DZEROP_WITH_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release; cmake --build build -j 48.
  g++ 13 (system), nvcc 12.0, A40 sm_86. MIT-only: sw_fast_0p_gpu --has-tmalign = 0, --has-rescore3d = 1.
- Python CLI: venv ~/zerop_v2/.venv (--system-site-packages on ~/frontier_testbed/env), pip install --no-deps -e . -> zerop 2.0.0.
- zerop --self-test: OK (copy score 466.7, decoy 31.15), 2026-12-17.
- Jobs: ~/frontier_testbed/zerop_master/jobs/v2_*.sh; results ~/frontier_testbed/zerop_master/e_review/v2/.
