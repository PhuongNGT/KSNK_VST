# RTMPose whole-body model

The original Drive file `dw-ll_ucoco_384.onnx` (134399116 bytes) is stored as a GitHub Release asset because it exceeds the 100 MB regular Git file limit.

[Download the original model](https://github.com/PhuongNGT/KSNK_VST/releases/download/public-import-20261231/dw-ll_ucoco_384.onnx). Save it in this directory under its original filename.

From the repository root:

```bash
curl -fL https://github.com/PhuongNGT/KSNK_VST/releases/download/public-import-20261231/dw-ll_ucoco_384.onnx -o models/rtmpose_wholebody_l/dw-ll_ucoco_384.onnx
printf "%s  %s\n" 724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843 models/rtmpose_wholebody_l/dw-ll_ucoco_384.onnx | sha256sum -c -
```

The release asset SHA-256 matches the original downloaded file. The model was not executed.
