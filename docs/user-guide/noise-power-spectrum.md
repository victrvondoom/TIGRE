# Measure directional noise power

Two reconstructions can have the same voxel variance but look different if
one concentrates noise at low spatial frequencies and the other at high
frequencies. A noise-power spectrum (NPS) measures that distribution without
averaging away differences between axes.

Use independently acquired, registered ROIs of the same uniform phantom,
reconstructed with identical settings. If both scans have equal independent
noise, the residual $d=(I_A-I_B)/\sqrt 2$ cancels the common signal and keeps
the single-scan variance. If their noise correlation is $\rho$, instead

$$
 \operatorname{Var}(d)=\sigma^2(1-\rho).
$$

Two reconstructions of the *same* acquisition are not independent repeats.
Misregistration, drift and changing object structure also contaminate the
difference. This utility does not check registration or correct these
effects.

## Frequency and normalization

Let $N$ be the number of samples, $v=\prod_i h_i$ the pixel area (2-D) or
voxel volume (3-D), and $w$ a rectangular or separable symmetric Hann
window. Subtract the window-weighted mean $\mu_w$ and compute

$$
 S(\boldsymbol f)=
 \frac{v}{\sum_j w_j^2}\left|
  \operatorname{DFT}\left\{w_j(d_j-\mu_w)\right\}
 \right|^2.
$$

The spectrum is two-sided and shifted so zero spatial frequency is at the
centre of each axis. Frequencies are in **cycles/mm**. The power density has
units of intensity squared times mm$^2$ for 2-D and intensity squared times
mm$^3$ for 3-D. The frequency-bin measure is $\Delta V_f=1/(Nv)$.
Parseval's identity means that $\sum_{\boldsymbol f} S(\boldsymbol f)\Delta
V_f$ equals the measured, window-normalized residual variance. This is not
a population variance correction. A Hann taper reduces boundary leakage
but changes frequency resolution and does not restore lost low-frequency
information.

A single ROI pair yields a noisy periodogram. Average spectra from
independent, representative phantom ROIs with the same shape and spacing
when a smoother estimate is needed. Do not apply a radial average if
directional artefacts are the question.

## Example

```python
from tigre.utilities.noise_power_spectrum import paired_noise_power

# a and b are registered 3-D ROIs. NumPy image axes are z, y, x.
result = paired_noise_power(a, b, (0.8, 0.25, 0.25), window="hann")
fz, fy, fx = result.frequency_axes
print(result.integrated_variance)
```

```matlab
% MATLAB axis order is x, y, z.
result = PairedNoisePower(a, b, [0.25, 0.25, 0.8], 'hann');
disp(result.integratedVariance)
```

For a discrete adjacent-voxel difference along axis $i$, the expected
spectral gain is $4\sin^2(\pi f_i h_i)$. The test suite applies this
known directional filter to a noise pair and checks the full measured
spectrum against the predicted result.

Reference: [AAPM Report 233: Performance Evaluation of Computed Tomography Systems](https://www.aapm.org/pubs/reports/RPT_233.pdf).
