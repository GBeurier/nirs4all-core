setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
[capabilities, raw] = nirs4all.nativeWorkspaceCapabilities();
assert(capabilities.operations.query.read_only && ~capabilities.operations.append.read_only);
file = fopen('octave-capabilities.json', 'w'); fprintf(file, '%s', raw); fclose(file);
[view, raw] = nirs4all.nativeWorkspace('moved', 'list', struct(), 'readOnly', true);
assert(view.revision == 5 && numel(view.result.runs) == 2);
assert(numel(view.result.unavailable.missing) == 2);
try
    nirs4all.nativeWorkspace('moved', 'list', struct('expected_revision', view.revision - 1));
    error('Unexpected stale read');
catch failure
    assert(~isempty(strfind(failure.message, 'revision_conflict')));
end
state = nirs4all.nativeWorkspace('moved', 'export_state', ...
    struct('artifact_id','custom','destination','extracted.bin','expected_revision',view.revision), 'readOnly', true);
assert(strcmp(state.result.codec, 'future.v3'));
selected = nirs4all.nativeWorkspace('moved', 'export_run', ...
    struct('run_id','run:r','destination','selected.json'), 'readOnly', true);
assert(strcmp(selected.result.sha256, view.result.runs(2).sha256));
file = fopen('list.json', 'w'); fprintf(file, '%s', raw); fclose(file);
dataset = nirs4all.nativeWorkspace('moved', 'export_dataset', ...
    struct('dataset_id','train.1','destination','train.json'), 'readOnly', true);
assert(strcmp(dataset.result.input_content_fingerprint, view.result.runs(1).input_content_fingerprint));
training = jsondecode(fileread('train.json'));
for host = {'python', 'r'}
    id = ['run:' host{1}];
    [response, raw] = nirs4all.nativeWorkspace('moved', 'query', struct('run_id', id), 'readOnly', true);
    assert(strcmp(response.workspace_id, view.workspace_id));
    assert(strcmp(response.result.targets(1).target_name, training.dataset.target_names{1}));
    assert(strcmp(response.result.targets(2).target_name, training.dataset.target_names{2}));
    file = fopen([host{1} '-query.json'], 'w'); fprintf(file, '%s', raw); fclose(file);
end
try
    fields = struct('artifact_id','custom','prediction_id','cold','dataset',struct());
    nirs4all.nativeWorkspace('moved', 'predict', fields);
    error('Unexpected controller admission');
catch failure
    assert(~isempty(strfind(failure.message, 'unavailable_controller')));
end
disp('Octave read both runs and refused the unavailable controller');
