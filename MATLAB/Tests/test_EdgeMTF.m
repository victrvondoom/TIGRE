function test_EdgeMTF()
% Analytic Gaussian edge; no projection or GPU work is needed.
sigma = 0.22;
h = 0.08;
x = (-64:64)*h;
edge = 0.5*(1 + erf(x/(sqrt(2)*sigma)));
result = EdgeMTF(edge,h);
oracle = exp(-2*(pi*sigma*result.frequencies).^2);
assert(max(abs(result.modulation-oracle)) < 1e-9);
assert(abs(result.mtf50 - sqrt(log(2)/2)/(pi*sigma)) < 2e-3);
limited = EdgeMTF(edge,h,1);
assert(limited.frequencies(end) <= 1 && isnan(limited.mtf10));

[X,Y] = ndgrid((-70:70)*0.20,(-92:92)*0.35);
roi = 0.5*(1+erf((X*5/13 + Y*12/13)/(sqrt(2)*0.24)));
fromROI = PlanarEdgeMTF(roi,[0.20,0.35],[5,12]/13,[71,93],0.04,3);
assert(abs(fromROI.mtf50 - sqrt(log(2)/2)/(pi*0.24)) < 0.02);
end
