# Task-based CT detectability

A noise standard deviation alone misses the direction and frequency of
noise. Compare two known-signal detection models on a reconstructed
phantom ROI using the expected reconstructed signal difference and a
directional noise power spectrum (NPS).

The task image is the difference between expected signal-present and
signal-absent reconstructions. If it already includes the reconstruction
blur, do not multiply its spectrum by an MTF again. Match the task and
NPS in shape, axis order, pitch, intensity units, and local reconstruction
conditions. Use a **two-sided, FFT-shifted** power density, not a radial
average or a one-sided PSD.

## Discrete model

Let $v$ be pixel area in 2-D or voxel volume in 3-D. For $N$ samples, set
$T=\operatorname{DFT}(t)/\sqrt N$ for task $t$, and
$\lambda_k=S_k/v$ for NPS $S_k$. The covariance is diagonal in the
unitary Fourier basis under a stationary circular noise model. On the
nonzero spatial-frequency bins,

$$
d_{\mathrm{PW}}'^2=\sum_{k\ne 0}\frac{|T_k|^2}{\lambda_k},
\qquad
d_{\mathrm{NPW}}'^2=
\frac{(\sum_{k\ne 0}|T_k|^2)^2}{\sum_{k\ne 0}|T_k|^2\lambda_k}.
$$

PW uses the inverse noise covariance to weight the task; NPW uses the
task directly as the template. The zero-frequency bin is never used, so
this does not measure detection of a global constant offset. Both
observers give $\|t-\bar t\|/\sigma$ for white noise with standard
deviation $\sigma$. Both scores are dimensionless. See
[Gang et al.](https://doi.org/10.1118/1.4883816) for model observers in CT
and [AAPM TG-233](https://www.aapm.org/pubs/reports/RPT_233.pdf) for the
standardized 2-D NPW measurement context. This utility does not implement
the full TG-233 measurement protocol.

## Example: the same feature rotated 90 degrees

Apply the circular filter $n_j=e_j+0.5e_{j-1}$ only along the columns,
where $e$ is white with unit variance. Its covariance eigenvalues are
$1.25+\cos(2\pi f_x h_x)$; its NPS is that expression multiplied by
pixel area. At a 0.5 mm pitch, equal-energy stripes at the Nyquist
frequency (1 cycle/mm) have $d'=6$ when alternating along that filtered
axis, and $d'=2$ when alternating along the other axis.

```python
import numpy as np
from tigre.utilities.task_detectability import task_detectability

pitch = (0.5, 0.5)
stripes = np.broadcast_to(0.125 * (-1.0) ** np.arange(24), (24, 24))
fx = np.fft.fftshift(np.fft.fftfreq(24, d=pitch[1]))
nps = 0.25 * np.broadcast_to(1.25 + np.cos(2 * np.pi * fx * pitch[1]), (24, 24))
print(task_detectability(stripes, nps, pitch))    # (6, 6)
print(task_detectability(stripes.T, nps, pitch))  # (2, 2)
```

```matlab
pitch = [0.5, 0.5];
stripes = repmat(0.125 * (-1).^(0:23), 24, 1);
fx = (-12:11) / (24 * pitch(2));
nps = 0.25 * repmat(1.25 + cos(2*pi*fx*pitch(2)), 24, 1);
[pwX, npwX] = TaskDetectability(stripes, nps, pitch);   % 6, 6
[pwY, npwY] = TaskDetectability(stripes.', nps, pitch); % 2, 2
```

## Limits

When using paired repeat-scan NPS, average spectra from independent,
registered, equal-noise pairs of representative ROIs on the same grid.
An individual periodogram has high bin-to-bin variance. Inverting it can
exaggerate PW in bins with spuriously low power. Do not silently replace
zero power by a tiny constant; non-DC zeros are rejected. Tapering can
also blur sharp spectral variation.

The model assumes the location and reconstructed signal are known,
task-present and task-absent noise share a covariance, and the ROI can be
treated as locally stationary with periodic boundaries. Results are
neither clinical performance estimates nor an observer study.
