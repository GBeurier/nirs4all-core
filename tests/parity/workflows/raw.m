addpath(getenv('NIRS4ALL_MATLAB'), getenv('NIRS4ALL_METHODS_MATLAB'));
names = strsplit(strtrim(fileread('cases.txt')));
file = fopen('octave.txt', 'w');
for i = 1:numel(names)
    try
        model = nirs4all.MultimodalPredictor.load([names{i} '.json']);
    catch failure
        if isempty(strfind(failure.message, 'Invalid multimodal predictor')), rethrow(failure); end
        fprintf(file, 'refused\n');
        continue;
    end
    cleanup = onCleanup(@() model.close());
    data = fullfile(getenv('NIRS4ALL_MULTIMODAL_FIXTURE'), 'predict.json');
    result = model.predict(nirs4all.dataset(data, getenv('NIRS4ALL_CORE_CLI')));
    output = fopen(['octave-' names{i} '.json'], 'w');
    fprintf(output, '%s', jsonencode(result));
    fclose(output);
    fprintf(file, '%s\n', model.targetNames{1});
    clear cleanup;
end
fclose(file);
