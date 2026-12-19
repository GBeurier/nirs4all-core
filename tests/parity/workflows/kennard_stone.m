setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
dataset = jsondecode(fileread('dataset.json'));
result = nirs4all.runPortablePipeline('recipe.json', dataset);
file = fopen('octave.json', 'w');
fputs(file, jsonencode(result));
assert(fclose(file) == 0);
