function test_SIRTDiscrepancy()
% An intentionally loose threshold should return exactly the first SIRT sweep.
geo.DSD=200;
geo.DSO=100;
geo.nVoxel=[12;10;8];
geo.dVoxel=[1;1;1];
geo.sVoxel=geo.dVoxel.*geo.nVoxel;
geo.nDetector=[16;12];
geo.dDetector=[1;1];
geo.sDetector=geo.dDetector.*geo.nDetector;
geo.offOrigin=[0;0;0];
geo.offDetector=[0;0];
geo.accuracy=0.5;
geo.mode='parallel';
angles=(0:7)*pi/8;
img=zeros(geo.nVoxel','single');
img(4:8,3:7,3:6)=1;
proj=Ax(img,geo,angles,'Siddon');
[a,h]=SIRT(proj,geo,angles,5,'noise_std',1e3,'verbose',false);
[b,~]=SIRT(proj,geo,angles,1,'verbose',false);
assert(numel(h)==1,'Discrepancy history must not be padded.');
assert(max(abs(a(:)-b(:)))<1e-6,'Returned iterate must be the first completed sweep.');
estimate=proj-Ax(a,geo,angles,'Siddon');
assert(abs(h(1)-norm(estimate(:))) <= 1e-5*max(1,h(1)));
end
