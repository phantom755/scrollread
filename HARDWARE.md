# Reading on a local machine

ScrollRead 0.1.1 adds two optional ways to run the original Argus v3 and Rectina m6 networks. The default command keeps its existing behavior. The CPU version speeds up both sampling and inference. The Windows version uses ONNX Runtime DirectML for inference. Neither retrains a model.

From a checkout, use a fresh Python 3.12 environment with PyTorch installed for the machine. The examples below assume that the two model files and windings from [the tutorial](README.md#try-it) are already under `data`. Use `scrollread get PHercParis4 data` to obtain them if needed. This downloads data. A named public scan can also fetch CT over the network while reading. A fully local test requires a local scan configuration and all relevant chunks. A missing chunk can be interpreted as air. Confirm input completeness independently.

## CPU

Install Numba with the extra below. These checks use synthetic data and need no checkpoints.

```sh
python -m pip install ".[cpu]"
python -m scrollread_cpu.check_cpu
python -m scrollread_cpu.check_sampling
python -m scrollread_cpu --cpu-threads 4 read --help
```

One example on a small part of a winding, with a reference for comparison, follows. Start each configuration in a separate output directory. The first run of the optimized code compiles kernels and needs a writable Numba cache.

```sh
scrollread read PHercParis4 data/PHercParis4/windings reference --models data/models --windings 25 25 --heights 13500 16000 --device cpu --batch 1 --memory 2 --cubes 1200 --processes 0
python -m scrollread_cpu --cpu-threads 8 read PHercParis4 data/PHercParis4/windings local --models data/models --windings 25 25 --heights 13500 16000
python -m scrollread.compare reference local
```

The launcher defaults to eight compute threads, batch size one, 2 GB of scan cache and 1,200 working cubes. Use one to eight threads up to the `NUMBA_NUM_THREADS` limit. Eight is the limit for the compute libraries. Surface preparation and file reads may use other workers. The Windows launcher lowers its own process priority. Memory needed for the complete process exceeds the scan cache.

The original loader supplies the weights. The optional implementation uses oneDNN convolutions and channels-last temporary storage. It accumulates double-precision moments in blocks and falls back to the original variance calculation for nearly constant channels. It bins bytes directly and combines the weighted and maximum depth projections in one pass. The sampler interpolates on the resident CPU cubes in the same corner order as the standard path.

For Python use, enter `with scrollread_cpu.session(4):` around a CPU call in a dedicated process. The context temporarily replaces shared ScrollRead functions. Do not use it while a second reader runs in the same process. Set `sampling=False` to compare the standard sampler with the accelerated networks. These bindings use version-sensitive PyTorch and ScrollRead internals. Re-run tests after dependency changes.

### CPU evidence

Ryzen 9 5900XT with 32 GB RAM, eight intra-op threads and one inter-op thread, Windows, Python 3.12, PyTorch 2.9.1+cpu, NumPy 2.2.6 and Numba 0.61.2. We set aside two of 25 windows for development and alternated execution order on the other 23. Each reader saw identical 17 × 640 × 640 input stacks. The original reader here is the 0.1.0 CPU path. Its network source and weights are unchanged in 0.1.1.

| Reader | Median reference | Median accelerated | Faster on | Decisions changed at 0.5 |
|---|---:|---:|---:|---:|
| Argus v3 | 3.067 s | 1.191 s | 23 / 23 | 0 / 9,420,800 |
| Rectina m6 | 3.046 s | 1.195 s | 23 / 23 | 0 / 9,420,800 |

The largest absolute probability change was below 2.39 × 10⁻⁷. A separate test timed three distinct PHerc. 211 regions from imports through disk output. These local reads used eight overlapping windows across two adjacent tiles per case, with the default passes. The repeated region helped develop the sampler. The other two were checked after integration with order reversed between the two locations.

| Winding and run | CT chunks | Reference | Accelerated | Byte-identical output tiles |
|---|---:|---:|---:|---:|
| w068 A | 214 | 59.64 s | 23.81 s | 4 / 4 |
| w068 B | 214 | 57.65 s | 23.76 s | 4 / 4 |
| w066 | 225 | 60.13 s | 24.41 s | 4 / 4 |
| w069 | 269 | 63.79 s | 23.78 s | 4 / 4 |
| Total | | 241.21 s | 95.76 s | 16 / 16 |

The measured throughput gain was **2.52×**. The timings exclude interpreter startup, creation of the local test data, online retrieval and initial compilation. They are specific to these cases. A further release check of w066 reproduced all four original tiles byte for byte using the packaged CPU launcher. This is a test of execution speed and consistency on known maps. It cannot establish better reading accuracy on unseen material.

## Windows DirectML

Use a separate environment to avoid mixing distributions of ONNX Runtime. The release check used ONNX 1.19.1 and ONNX Runtime DirectML 1.24.4 on a Radeon RX 7900 XTX.

```sh
python -m pip install ".[directml]"
scrollread read PHercParis4 data/PHercParis4/windings radeon --models data/models --windings 25 25 --heights 13500 16000 --device directml --batch 1 --memory 2 --cubes 1200
python -m scrollread.compare reference radeon
```

This mode uses a fixed batch of one with no separate input processes. Specify `--dml-adapter 0` to select the first DirectML device. Only the two named checkpoints from `scrollread get` are supported. The loader checks each digest, exports to an in-memory FP32 ONNX graph and requires DirectML as the first provider. ONNX Runtime may still register CPU for host operations. The adapter disables runtime fallback. Scan sampling, grey scaling and map assembly use the CPU. Export can emit a warning about instance normalization computing statistics for the current input. There is no training step.

`--dml-views 8` applies all eight rotations and reflections of the square to each stack without changing its depth order. It undoes each transform, averages the probabilities per reader and then uses the usual mean of log odds across the requested passes. The default is one view. To check depth or orientation, use the ordinary `--passes` argument in separate runs. For instance, `--passes argus-v3:0r,rectina-m6:4r` reverses depth within each stack. Avoid pooling a reversed control with the forward reading.

### What differed on the Radeon

On the same two w066 tiles, each run read the same 225 CT chunks. In the first window from each reader, the one-view maximum absolute probability differences against PyTorch CPU were 2.63 × 10⁻⁶ or less for Argus v3 and 1.32 × 10⁻⁶ or less for Rectina m6. No decision at 0.5 changed on either of these windows.

| Compared with standard CPU | Changed ink values of 524,288 | Largest 8-bit change | Changed papyrus values | Change in missing-data masks |
|---|---:|---:|---:|---:|
| Packaged CPU | 0 | 0 | 0 | 0 |
| DirectML, one view | 7 | 1 | 0 | 0 |
| DirectML, eight views | 391,235 | 55 | 0 | 0 |

Eight views are an **experimental alternative**. These figures show how much the output changes. They give no evidence of increased accuracy. Do not mix these tiles in a single reading. The new CLI checks DirectML settings when resuming, but older installations cannot enforce this.

## How to compare two runs

`python -m scrollread.compare REFERENCE CANDIDATE` checks compatible reading metadata, paired ink and papyrus maps, tile addresses and unfinished writes. It compares compressed bytes and decoded pixels separately. The pixel count includes zeros for unavailable samples within the written tiles and excludes tile padding outside the map. Coverage changes count transitions to or from zero. The command cannot detect two equally incomplete inputs or determine if either reading is correct. Use it on completed output directories. No GPU or model files are needed for this comparison.

To run the usual tests, install `.[test]` and use `python -m pytest -q`. The DirectML tests include synthetic orientations, grey tables, checkpoint rejection, provider selection and the resume guard. They run even on machines without a DirectML device. The six CPU tests in the two commands near the top of this guide require the CPU extra.
