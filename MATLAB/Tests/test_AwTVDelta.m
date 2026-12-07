function test_AwTVDelta()
% The MATLAB array's first index is physical x. A different delta for z
% should travel with the third index when the volume is permuted. Needs a GPU.
[x,y,z] = ndgrid(0:10, 0:6, 0:4);
img = single(0.001 * (x + z) + 0.005 * (x > 5) ...
    + 0.012 * (y > 2) + 0.018 * (z > 1));
ids = GpuIds();
ids.devices = ids.devices(1);
delta = [0.003, 0.009, 0.021];
update = @(v, d) minimizeAwTV(v, 0.012, 1, d, 'gpuids', ids);

a = update(img, delta);
b = update(permute(img, [3 2 1]), delta([3 2 1]).');
b = permute(b, [3 2 1]);
assert(max(abs(a(:) - b(:))) < 1e-6, 'The delta tuple must follow physical axes.');
assert(isequal(update(img, -0.005), update(img, single([0.005 -0.005 0.005]))), ...
    'Equal magnitudes must match the scalar AW update.');
end
