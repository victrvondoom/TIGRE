function result = PlanarEdgeMTF(image, spacingMM, normal, edgeCenter, binWidthMM, halfWidthMM)
%PLANAREDGEMTF Measure the spatial response of a known planar CT edge ROI.
% SPACINGMM, NORMAL and EDGECENTER follow MATLAB image axis order (x,y,z);
% NORMAL is a physical direction and EDGECENTER is in one-based voxel
% coordinates. BINWIDTHMM and HALFWIDTHMM set the distance bins. Use an
% isolated edge with both plateaus inside the ROI. Empty bins are rejected.
% See EdgeMTF for the returned fields and interpretation.

validateattributes(image, {'numeric'}, {'real','finite','nonempty'}, mfilename, 'image');
sz = size(image);
dim = numel(sz);
if dim ~= 2 && dim ~= 3
    error('TIGRE:PlanarEdgeMTF:Size', 'image must be a 2-D or 3-D ROI.');
end
validateattributes(spacingMM, {'numeric'}, {'real','finite','vector','numel',dim,'positive'}, mfilename, 'spacingMM');
validateattributes(normal, {'numeric'}, {'real','finite','vector','numel',dim}, mfilename, 'normal');
validateattributes(edgeCenter, {'numeric'}, {'real','finite','vector','numel',dim}, mfilename, 'edgeCenter');
validateattributes(binWidthMM, {'numeric'}, {'real','finite','scalar','positive'}, mfilename, 'binWidthMM');
validateattributes(halfWidthMM, {'numeric'}, {'real','finite','scalar','positive'}, mfilename, 'halfWidthMM');
spacingMM = double(spacingMM(:)).';
edgeCenter = double(edgeCenter(:)).';
normal = double(normal(:)).';
n = norm(normal);
if ~isfinite(n) || n == 0 || any(edgeCenter < 1 | edgeCenter > sz)
    error('TIGRE:PlanarEdgeMTF:Edge','A nonzero normal and an interior edge point are required.');
end
step = spacingMM .* (normal / n);
nyquist = 0.5 / max(abs(step));
width = double(binWidthMM);
nHalf = double(halfWidthMM) / width;
if nHalf < 4 || nHalf > numel(image) / 2
    error('TIGRE:PlanarEdgeMTF:Bins','Requested widths must allow at least nine occupied bins.');
end
nHalf = floor(nHalf);
count = 2*nHalf+1;
dist = zeros(sz);
for axis = 1:dim
    sh = ones(1,dim);
    sh(axis) = sz(axis);
    offset = ((1:sz(axis)) - edgeCenter(axis)) * step(axis);
    dist = dist + reshape(offset, sh);
end
inside = abs(dist) < (nHalf + 0.5) * width;
bin = floor(dist(inside) / width + 0.5) + nHalf + 1;
valid = bin >= 1 & bin <= count;
bin = bin(valid);
occupancy = accumarray(bin(:), ones(numel(bin),1), [count 1]);
if any(occupancy == 0)
    error('TIGRE:PlanarEdgeMTF:EmptyBins','Empty edge bins: increase bin width or adjust the ROI.');
end
samples = double(image(inside));
samples = samples(valid);
scale = max(abs(samples));
if scale == 0
    error('TIGRE:PlanarEdgeMTF:Contrast','The edge must have nonzero end-to-end contrast.');
end
profile = accumarray(bin(:), samples(:)/scale, [count 1]) ./ occupancy;
result = EdgeMTF(profile, width, nyquist);
end
