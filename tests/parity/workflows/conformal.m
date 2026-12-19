setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
model = nirs4all.loadCalibrated('calibrated.n4a');
input = jsondecode(fileread('input.json'));
ids = input.sample_ids;
prediction = nirs4all.predictCalibrated(model, input.x, ids);
metrics = nirs4all.conformalMetrics(model, prediction, input.y, ids);
refused = '';
try
    nirs4all.conformalMetrics(model, prediction, input.y, flipud(ids));
catch err
    assert(~isempty(strfind(err.message, 'identities')), err.message);
    refused = 'identities';
end
assert(~isempty(refused));
file = fopen('octave.json', 'w');
fputs(file, jsonencode(struct('prediction', prediction, 'metrics', metrics, 'refused', refused)));
assert(fclose(file) == 0);
