function result = PairedNoisePower(imageA, imageB, voxelSizeMM, window)
%PAIREDNOISEPOWER Two-sided spatial NPS from two registered repeat scans.
% Use independent, equal-noise images of the same uniform phantom ROI.
% VOXELSIZEMM follows MATLAB image axes (x, y, z). WINDOW is 'none' (default)
% or 'hann'. Result fields are frequencyAxes (cycles/mm), power, binVolume
% and integratedVariance. A 2-D result uses pixel area; a 3-D result uses
% the voxel volume. No radial averaging or spectrum folding is performed.
% Measurement convention: AAPM TG 233, Performance Evaluation of CT Systems.

if nargin < 4
    window = 'none';
end
validateattributes(imageA, {'numeric'}, {'real','nonempty','finite'}, mfilename, 'imageA');
validateattributes(imageB, {'numeric'}, {'real','nonempty','finite'}, mfilename, 'imageB');
shape = size(imageA);
dim = numel(shape);
if (dim ~= 2 && dim ~= 3) || any(shape < 4) || ~isequal(shape, size(imageB))
    error('TIGRE:PairedNoisePower:Size', 'ROIs must have the same 2-D or 3-D shape, with at least four samples per axis.');
end
validateattributes(voxelSizeMM, {'numeric'}, {'real','finite','positive','vector','numel',dim}, mfilename, 'voxelSizeMM');
if ~(ischar(window) && isrow(window)) && ~(isstring(window) && isscalar(window))
    error('TIGRE:PairedNoisePower:Window', 'Window must be ''none'' or ''hann''.');
end
if ~strcmp(window,'none') && ~strcmp(window,'hann')
    error('TIGRE:PairedNoisePower:Window', 'Window must be ''none'' or ''hann''.');
end

spacing = double(voxelSizeMM(:)).';
voxelVolume = prod(spacing);
totalVolume = voxelVolume * numel(imageA);
if ~isfinite(totalVolume) || totalVolume <= 0
    error('TIGRE:PairedNoisePower:Volume', 'Voxel pitch yields an unrepresentable physical volume.');
end
noise = (double(imageA) - double(imageB)) / sqrt(2);
if strcmp(window, 'hann')
    w = ones(shape);
    for axis = 1:dim
        sh = ones(1, dim);
        sh(axis) = shape(axis);
        taper = 0.5 - 0.5*cos(2*pi*(0:shape(axis)-1)/(shape(axis)-1));
        w = w .* reshape(taper, sh);
    end
    energy = sum(w(:).^2);
    noise = w .* (noise - dot(w(:),noise(:))/sum(w(:)));
else
    energy = numel(imageA);
    noise = noise - mean(noise(:));
end

scale = voxelVolume / energy;
if ~isfinite(scale) || scale <= 0
    error('TIGRE:PairedNoisePower:Scale', 'The spectrum normalization is not representable.');
end
power = fftshift((abs(fftn(noise)) * sqrt(scale)).^2);
binVolume = 1 / totalVolume;
integratedVariance = sum(power(:)) * binVolume;
if ~isfinite(binVolume) || ~isfinite(integratedVariance)
    error('TIGRE:PairedNoisePower:Variance', 'The frequency grid or integrated variance is not representable.');
end
frequencyAxes = cell(1,dim);
for axis = 1:dim
    count = shape(axis);
    f = (-floor(count/2):ceil(count/2)-1) / (count * spacing(axis));
    if any(~isfinite(f))
        error('TIGRE:PairedNoisePower:Grid','The frequency grid is not representable.');
    end
    frequencyAxes{axis} = f;
end
result = struct('frequencyAxes',{frequencyAxes}, 'power',power, ...
    'binVolume',binVolume, 'integratedVariance',integratedVariance);
end
