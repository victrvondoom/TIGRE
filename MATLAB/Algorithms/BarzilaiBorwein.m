function [image, resL2] = BarzilaiBorwein(proj, geo, angles, niter, varargin)
%BARZILAIBORWEIN Least-squares reconstruction with the BB1 spectral step.
%   IMAGE = BARZILAIBORWEIN(PROJ,GEO,ANGLES,NITER) starts from zero and
%   applies at most NITER updates. The first step minimizes the residual
%   along the backprojected residual. Subsequent steps divide the squared
%   image displacement by the squared change in its projections, equivalent
%   to BB1 for an exact adjoint. There is one forward and backprojection per
%   update plus one startup forward projection. The last forward
%   projection is skipped when only the image is requested.
%   [IMAGE,RESL2] also returns one residual norm per completed update.
%   Pass 'gpuids', IDS to select GPUs. Inputs are host single projections.
%
%   The 'matched' backprojector is not exactly the adjoint. Convergence and
%   monotone residuals are not guaranteed. No nonnegativity or TV is imposed.
%   Reference: Barzilai and Borwein (1988), doi:10.1093/imanum/8.1.141.

validateattributes(proj, {'single'}, {'real'}, mfilename, 'proj');
validateattributes(niter, {'numeric'}, {'scalar','integer','nonnegative','finite'}, mfilename, 'niter');
options = inputParser;
addParameter(options, 'gpuids', []);
parse(options, varargin{:});
projectorOptions = {};
if ~isempty(options.Results.gpuids)
    projectorOptions = {'gpuids', options.Results.gpuids};
end

image = zeros(geo.nVoxel.', 'single');
residual = proj;
resL2 = zeros(1, 0);
if nargout > 1
    resL2 = zeros(1, niter);
end
done = 0;
for k = 1:niter
    direction = Atb(residual, geo, angles, 'matched', projectorOptions{:});
    if k == 1
        projected = Ax(direction, geo, angles, 'Siddon', projectorOptions{:});
        descent = dot(double(residual(:)), double(projected(:)));
        curvature = squaredNorm(projected);
        if ~isfinite(descent) || ~isfinite(curvature)
            error('TIGRE:BarzilaiBorwein:Nonfinite', 'Non-finite first-step data.');
        end
        if descent <= 0 || curvature <= 0
            break;
        end
        initialStep = descent / curvature;
        step = initialStep;
        clear projected;
    end

    updated = image + step * direction;
    clear direction;
    distance2 = squaredNorm(updated - image);
    if distance2 == 0
        break;
    end
    if ~isfinite(distance2)
        error('TIGRE:BarzilaiBorwein:Nonfinite', 'Non-finite image update.');
    end

    if k == niter && nargout < 2
        image = updated;
        return;
    end

    nextResidual = proj - Ax(updated, geo, angles, 'Siddon', projectorOptions{:});
    change2 = squaredNorm(residual - nextResidual);
    if ~isfinite(change2)
        error('TIGRE:BarzilaiBorwein:Nonfinite', 'Non-finite projection change.');
    end
    if change2 > 0
        step = distance2 / change2;
    else
        step = initialStep;
    end
    image = updated;
    residual = nextResidual;
    done = k;
    if nargout > 1
        resL2(k) = double(norm(residual(:)));
    end
end
if nargout > 1
    resL2 = resL2(1:done);
end
end

function value = squaredNorm(x)
value = double(norm(x(:)))^2;
end
