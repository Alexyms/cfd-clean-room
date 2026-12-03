// Prompt 104: one IEEE division and one reciprocal under the core's CUDA flags,
// whose DFMA instructions the probe's `libm` command counts, so that the device
// form's fused operations can be told from those of the divisions it holds
// (log's invalid operation; pow's 1 / x^2 and its invalid operation). Never
// launched.

__global__ void division104_kernel(double* x) { x[0] = x[1] / x[2]; }

__global__ void reciprocal104_kernel(double* x) { x[0] = 1 / x[1]; }
