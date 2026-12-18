setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
[view, raw] = nirs4all.nativeWorkspace('moved', 'list', struct(), 'readOnly', true);
assert(numel(view.result.sdk_attempts) == 2);
assert(isempty(view.result.runs));
ref = view.result.unavailable;
assert(strcmp(ref.state.codec, 'joblib'));
try
    fields = struct('artifact_id', ref.artifact_id, 'prediction_id', 'cold', 'dataset', struct());
    nirs4all.nativeWorkspace('moved', 'predict', fields);
    error('Unexpected controller admission');
catch failure
    assert(~isempty(strfind(failure.message, 'unavailable_controller')));
end
response = nirs4all.nativeWorkspace('moved', 'restore_sdk_v5', ...
    struct('destination', 'restored'), 'readOnly', true);
assert(strcmp(response.result.sha256, view.result.sdk_store.sha256));
verified = nirs4all.nativeWorkspace('moved', 'verify_sdk_v5', struct('source', 'restored'), 'readOnly', true);
assert(strcmp(verified.result.sha256, response.result.sha256));
file = fopen('catalog.json', 'w'); fprintf(file, '%s', raw); fclose(file);
