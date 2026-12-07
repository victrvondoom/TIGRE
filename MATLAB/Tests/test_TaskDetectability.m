function tests = test_TaskDetectability
    tests = functiontests(localfunctions);
end

function testWhite(testCase)
    pitch = [0.36, 0.8, 2];
    task = reshape(mod(0:119, 5), [4, 5, 6]);
    nps = 1.7^2 * prod(pitch) * ones(size(task));
    nps(3, 3, 4) = 0;
    expected = norm(task(:) - mean(task(:))) / 1.7;
    [pw, npw] = TaskDetectability(task + 19, nps, pitch);
    verifyEqual(testCase, [pw, npw], [expected, expected], 'RelTol', 1e-12);
end

function testDirection(testCase)
    n = 24;
    taskX = repmat(0.125 * (-1).^(0:n-1), n, 1);
    variance = 1.25 + cos(2*pi*(-n/2:n/2-1)/n);
    nps = 0.25 * repmat(variance, n, 1);
    [pwX, npwX] = TaskDetectability(taskX, nps, [0.5, 0.5]);
    [pwY, npwY] = TaskDetectability(taskX.', nps, [0.5, 0.5]);
    [pwXY, npwXY] = TaskDetectability(taskX + taskX.', nps, [0.5, 0.5]);
    verifyEqual(testCase, [pwX, npwX, pwY, npwY, pwXY, npwXY], ...
        [6, 6, 2, 2, sqrt(40), 18/sqrt(22.5)], 'RelTol', 1e-12);
    nps(1, 2) = 0;
    verifyError(testCase, @() TaskDetectability(taskX, nps, [0.5, 0.5]), ...
        'TIGRE:TaskDetectability:PowerZero');
end
