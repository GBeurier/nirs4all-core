setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
dataset = jsondecode(fileread('dataset.json'));
args = argv();
recipe_path = 'recipe.json';
if ~isempty(args)
    recipe_path = args{1};
end
result = nirs4all.runPortablePipeline(recipe_path, dataset);
file = fopen('octave.json', 'w');
fputs(file, jsonencode(result));
assert(fclose(file) == 0);
