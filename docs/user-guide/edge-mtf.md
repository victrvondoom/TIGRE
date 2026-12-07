# Measure spatial resolution with an edge

An image of a sharp, flat boundary blurs into an **edge-spread function**
(ESF). Along a physical unit normal $\hat n$, a voxel centre $\boldsymbol r$
has signed distance $s=\hat n\cdot(\boldsymbol r-\boldsymbol r_0)$. The
module bins image values by $s$, yielding a sampled edge profile $E(s)$.
The line-spread function and modulation transfer function are

$$
 L(s) = \frac{dE}{ds},\qquad
 \mathrm{MTF}(f) =
 \frac{|\mathcal F\{L\}(f)|}{|\mathcal F\{L\}(0)|}.
$$

Frequency $f$ is **cycles/mm**, not temporal hertz. The difference of two
samples separated by $\Delta s$ integrates $L$ over one interval, giving
a normalized response $\sin(\pi f\Delta s)/(\pi f\Delta s)$. We divide out
that response only in the reported band. This does not remove binning,
detector/voxel aperture, noise, or aliasing. Zero padding makes the chart
and crossing interpolation finer, not the measurements.

## Nyquist guard and limits

For voxel pitches $h_i$, only the frequencies on the normal within the
native grid's Nyquist box are reported, up to

$$
 f_{\max} = \min\!\left(\frac{1}{2\Delta s},\
                 \frac{1}{2\max_i(h_i|\hat n_i|)}\right).
$$

An oversampled edge bin does not make the native slices finer.
MTF50 and MTF10 are the first downward crossings of 0.50 and 0.10; a
missing in-band crossing is returned as `None` (Python) or `NaN` (MATLAB).
No curve is fitted or extrapolated. Ringing or sampling errors can lift
the measured curve above one; it is not clipped.

**The frequency cap does not remove aliasing inside the band.** In the
included numerical tests, sampling the same narrow Gaussian edge at 0.8
mm pitch yields very different values near Nyquist when the edge moves by
half a voxel. Verify adequate sampling and use repeated edge positions
before interpreting such values. A nonlinear CT reconstruction can depend
on object contrast, position and noise, so report the phantom and
reconstruction conditions with any measured curve.

Use an isolated, known planar edge in a small ROI with both plateaus
present. Supply the plane normal and a point on it; this utility does not
detect an edge automatically. It rejects empty distance bins; increase
the bin width or adjust the ROI, rather than treating missing samples as
zero. The low-level ESF routine is useful if you already have the profile.

## Gaussian reference example

For a Gaussian line-spread function with standard deviation $\sigma$ in mm,
the analytic MTF is $\exp(-2\pi^2\sigma^2 f^2)$. Its crossing at amplitude
$p$ is $f_p=\sqrt{-\ln(p)/2}/(\pi\sigma)$. For $\sigma=0.22$ mm, this
gives approximately 0.852 cycles/mm at 50% and 1.552 cycles/mm at 10%.

```python
import numpy as np
from scipy.special import erf
from tigre.utilities.edge_mtf import edge_mtf

sigma = 0.22
x = np.arange(-64, 65) * 0.08
edge = 0.5 * (1 + erf(x / (np.sqrt(2) * sigma)))
result = edge_mtf(edge, spacing_mm=0.08)
print(result.mtf50, result.mtf10)
```

```matlab
sigma = 0.22;
x = (-64:64) * 0.08;
edge = 0.5 * (1 + erf(x / (sqrt(2) * sigma)));
result = EdgeMTF(edge, 0.08);
disp([result.mtf50 result.mtf10])
```

For image input, use `planar_edge_mtf` or `PlanarEdgeMTF`. The vectors
follow image axis order (NumPy z/y/x versus MATLAB x/y/z), and the edge
point is in zero-based voxel coordinates in Python and one-based voxel
coordinates in MATLAB.

Reference: [AAPM Report 233: Performance Evaluation of Computed Tomography Systems](https://www.aapm.org/pubs/reports/RPT_233.pdf).
