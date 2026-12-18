% The native transport keeps ragged arrays, missing targets and singleton axes.
setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);

switch getenv('NIRS4ALL_RAGGED_ACTION')
    case 'fit'
        policies = jsondecode(fileread('policies.json'));
        model = nirs4all.runMultimodal(fileread('train.json'), ...
            fileread('pipeline.json'), policies, 'runId', 'run:octave');
        model.export('octave.json');
    case 'reopen'
        records = {fileread('predict.json'), fileread('predict-fresh.json')};
        labels = {'original', 'fresh'};
        for producer = {'python', 'r', 'octave', 'node'}
            host = producer{1};
            model = nirs4all.NativeMultimodal.load(['selected-' host '.json']);
            if strcmp(host, 'python'), pythonModel = model; end
            for k = 1:numel(records)
                [~, raw] = model.predict(records{k}, 'runId', ...
                    ['run:octave:' host ':' labels{k}]);
                file = fopen(['octave-from-' host '-' labels{k} '.json'], 'wb');
                assert(file >= 0);
                fprintf(file, '%s', raw);
                assert(fclose(file) == 0);
            end
        end
        retrained = pythonModel.retrain(fileread('train.json'), ...
            'runId', 'run:retrain:octave');
        retrained.export('retrained-octave.json');
    otherwise
        error('Expected NIRS4ALL_RAGGED_ACTION fit or reopen');
end
