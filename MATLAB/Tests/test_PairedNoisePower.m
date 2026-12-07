function test_PairedNoisePower()
% A single tone and an anisotropic 3-D paired noise case; no GPU needed.
[x,y] = ndgrid(0:18, 0:31);
noise = 3*cos(2*pi*7*y/32);
signal = x.*y + 100;
r = PairedNoisePower(signal+sqrt(2)*noise, signal,[0.8,0.25]);
assert(abs(r.integratedVariance-4.5) < 1e-12);
[~,cols] = find(r.power > 1e-12);
assert(numel(cols)==2);
assert(max(abs(r.frequencyAxes{2}(cols) - [-7/8,7/8])) < 1e-12);

rng(41);
a = randn(13,18,21);
b = randn(13,18,21);
r = PairedNoisePower(a,b,[0.8,0.5,0.25],'hann');
d = (a-b)/sqrt(2);
h = @(n) (0.5-0.5*cos(2*pi*(0:n-1)/(n-1)));
w = reshape(h(13),[13 1 1]).*reshape(h(18),[1 18 1]).*reshape(h(21),[1 1 21]);
m = sum(d(:).*w(:))/sum(w(:));
expected = sum(((d(:)-m).*w(:)).^2)/sum(w(:).^2);
assert(abs(r.integratedVariance-expected)<1e-12);
end
