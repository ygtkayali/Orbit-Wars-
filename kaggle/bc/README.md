# BC Kaggle Runner

This runner is separate from `kaggle/runner`.

It trains BC from the uploaded cache dataset:

- code dataset: `yigitkayali/orbitwars-bc-code`
- cache dataset: `yigitkayali/orbit-wars-bc`
- kernel: `yigitkayali/bc-runner`

Run:

```bash
./kaggle/bc/push.sh
```

Watch and pull output:

```bash
kaggle kernels status yigitkayali/bc-runner
kaggle kernels output yigitkayali/bc-runner -p kaggle/bc/out
```

Edit training args in `kaggle/bc/kaggle_run.py`.
