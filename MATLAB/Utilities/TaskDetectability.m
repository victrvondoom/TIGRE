function [prewhitening, nonprewhitening] = TaskDetectability(task, noise_power, voxel_size_mm)
%TASKDETECTABILITY Compute two Fourier-observer d-primes for an image task.
%   [PW, NPW] = TASKDETECTABILITY(TASK, NOISE_POWER, VOXEL_SIZE_MM)
%   TASK is the real reconstructed signal-present minus signal-absent
%   2-D or 3-D image. NOISE_POWER is a two-sided, FFT-shifted noise
%   power density in intensity squared times mm^ndims(TASK), on the same
%   grid. It must be well estimated, positive outside DC, and inversion
%   symmetric. VOXEL_SIZE_MM lists pitches in MATLAB array dimension order.
%   Both observers ignore DC and yield zero for a constant TASK.
%
%   Assumes known signal and location, equal covariance, and stationary
%   circular noise within the ROI. The PW observer is ideal under these
%   assumptions for Gaussian noise. See Gang et al. (2014),
%   doi:10.1118/1.4883816. These are not human-reader performance measures.

    validateattributes(task, {'numeric'}, {'real', 'finite', 'nonsparse'});
    dims = ndims(task);
    if ~ismember(dims, [2, 3]) || any(size(task) < 2)
        error('TIGRE:TaskDetectability:TaskSize', 'task must be a real 2-D or 3-D array');
    end
    validateattributes(noise_power, {'numeric'}, {'real', 'finite', 'nonnegative', 'nonsparse'});
    if ~isequal(size(noise_power), size(task))
        error('TIGRE:TaskDetectability:PowerSize', 'noise_power must be on the task grid');
    end
    validateattributes(voxel_size_mm, {'numeric'}, ...
        {'real', 'finite', 'positive', 'vector', 'numel', dims, 'nonsparse'});

    power = ifftshift(double(noise_power));
    power(1) = 1;
    if any(power(:) <= 0)
        error('TIGRE:TaskDetectability:PowerZero', 'noise_power must be positive away from DC');
    end
    idx = cell(1, dims);
    for axis = 1:dims
        idx{axis} = [1, size(task, axis):-1:2];
    end
    reverse_power = power(idx{:});
    if any(abs(power(:) - reverse_power(:)) > 1e-6 .* min(power(:), reverse_power(:)))
        error('TIGRE:TaskDetectability:Asymmetric', 'noise_power must be inversion symmetric');
    end
    sample_volume = prod(double(voxel_size_mm));
    if ~isfinite(sample_volume) || sample_volume <= 0
        error('TIGRE:TaskDetectability:Volume', 'sample volume is not representable');
    end
    power(1) = sample_volume;
    sigma = sqrt(power(:) ./ sample_volume);
    if any(sigma <= 0) || any(~isfinite(sigma))
        error('TIGRE:TaskDetectability:Covariance', 'noise covariance is not representable');
    end
    if all(task(:) == task(1))
        prewhitening = 0;
        nonprewhitening = 0;
        return;
    end
    amplitude = abs(fftn(double(task)) ./ sqrt(numel(task)));
    amplitude = amplitude(:);
    amplitude(1) = 0;
    energy_root = norm(amplitude);
    prewhitening = norm(amplitude ./ sigma);
    nonprewhitening = energy_root / norm((amplitude ./ energy_root) .* sigma);
    if ~(isfinite(prewhitening) && isfinite(nonprewhitening) && ...
            prewhitening > 0 && nonprewhitening > 0)
        error('TIGRE:TaskDetectability:Range', 'task detectability is not representable');
    end
end
