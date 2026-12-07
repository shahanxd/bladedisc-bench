# bladedisc-bench

me poking at [BladeDISC](https://github.com/alibaba/BladeDISC), alibaba's dynamic-shape ML compiler, to understand how it actually fuses ops when shapes keep changing. half benchmarks, half reading the compiler source with a pen.

the cleaned-up reproduction (with the DVM paper next to it) lives in [ml-compiler-bench](https://github.com/shahanxd/ml-compiler-bench). this repo is the messier workbench that came before it.

## what's here

- **`tests/`**: small experiments, each run in eager pytorch and through BladeDISC.
  - `ex1_*`: a chain of ~10 elementwise + reduction ops (layernorm + gelu + residual written out by hand) across 8 different shapes. eager launches a kernel per op, BladeDISC should fuse it into 1-2 and not recompile per shape.
  - `ex1_pt_diagnostics.py`: the same chain through `torch.compile` with dynamo logging on, to see why it kept recompiling.
  - `ex2_*`: the control case. one big `torch.mm`, which is already cuBLAS, so there's nothing to fuse and BladeDISC shouldn't help.
  - `ex3_*`: the shape sweep that finally ran clean, on BladeDISC (pytorch 2.0.1) and on latest pytorch.
  - `start_bladedisc.sh` / `start_latest_pytorch.sh`: the docker containers i ran them in.
- **`ir_comparison/`**: the same tiny BERT-ish model lowered through Torch-MLIR (stablehlo) and BladeDISC (mhlo), so the two IRs can be compared side by side. it has its own [README](ir_comparison/README.md).
- **`BladeDISC-main/`**: the BladeDISC source, vendored so i could annotate it. my comments are in `tao_compiler/mlir/disc/transforms/lhlo_fusion.cc`, mostly around how the `FusionPlan` gets built.

## running

everything runs in docker with a GPU (i used an RTX 3050 laptop, 4gb, through WSL2):

```bash
bash tests/start_bladedisc.sh        # BladeDISC on pytorch 2.0.1, runs ex1
bash tests/start_latest_pytorch.sh   # a shell in NVIDIA's pytorch container
```

both scripts expect this repo at `~/bladedisc-bench`.
