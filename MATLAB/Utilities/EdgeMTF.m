function result = EdgeMTF(edgeResponse, spacingMM, nativeNyquist)
%EDGEMTF Measure a uniformly sampled edge's modulation transfer function.
% SPACINGMM is the sample spacing in millimetres. NATIVENYQUIST optionally
% limits the reported frequencies further, in cycles/mm. Returned fields
% are frequencies, modulation, nyquist, mtf50 and mtf10; an absent
% crossing is NaN. Supply an edge with both plateaus inside the profile.
% The correction is for the first difference only, not the detector or
% voxel aperture, binning, aliasing, or any reconstruction artefact.

validateattributes(edgeResponse, {'numeric'}, {'real','finite','vector'}, mfilename, 'edgeResponse');
validateattributes(spacingMM, {'numeric'}, {'real','finite','scalar','positive'}, mfilename, 'spacingMM');
if numel(edgeResponse) < 8
    error('TIGRE:EdgeMTF:Samples', 'Supply at least eight edge samples.');
end
spacingMM = double(spacingMM);
nyquist = 0.5 / spacingMM;
if ~isfinite(nyquist)
    error('TIGRE:EdgeMTF:Spacing', 'Spacing is too small to express the Nyquist limit.');
end
if nargin >= 3 && ~isempty(nativeNyquist)
    validateattributes(nativeNyquist, {'numeric'}, {'real','finite','scalar','positive'}, mfilename, 'nativeNyquist');
    nyquist = min(nyquist, double(nativeNyquist));
end
edge = double(edgeResponse(:)).';
scale = max(abs(edge));
if scale == 0
    error('TIGRE:EdgeMTF:Contrast', 'The edge must have nonzero end-to-end contrast.');
end
edge = edge / scale;
if abs(edge(end) - edge(1)) <= 32 * eps
    error('TIGRE:EdgeMTF:Contrast', 'The edge must have nonzero end-to-end contrast.');
end
line = diff(edge);
nfft = 2^nextpow2(4*numel(line));
f = (0:nfft/2) / (nfft*spacingMM);
keep = f <= nyquist;
f = f(keep);
amplitude = abs(fft(line, nfft));
amplitude = amplitude(1:numel(f)) / amplitude(1);
arg = pi * f * spacingMM;
response = ones(size(f));
response(2:end) = sin(arg(2:end)) ./ arg(2:end);
modulation = amplitude ./ response;
result = struct('frequencies', f, 'modulation', modulation, 'nyquist', nyquist, ...
    'mtf50', firstDowncrossing(f, modulation, 0.5), ...
    'mtf10', firstDowncrossing(f, modulation, 0.1));
end

function crossed = firstDowncrossing(f, m, level)
i = find(m(1:end-1) > level & m(2:end) <= level, 1, 'first');
if isempty(i)
    crossed = NaN;
else
    crossed = f(i) + (f(i+1)-f(i)) * (m(i)-level) / (m(i)-m(i+1));
end
end
