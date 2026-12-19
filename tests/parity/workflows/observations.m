setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
requests = jsondecode(fileread('requests.json'));
for i = 1:numel(requests)
    try
        [~, raw] = nirs4all.nativeWorkspace('backup', 'query_observations', ...
            requests(i).fields, 'readOnly', true);
    catch failure
        if isempty(strfind(failure.message, 'revision_conflict')), rethrow(failure); end
        raw = '"revision_conflict"';
    end
    file = fopen(['octave-' requests(i).key '.json'], 'w');
    fprintf(file, '%s', raw);
    fclose(file);
end
