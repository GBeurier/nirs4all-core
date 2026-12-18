% Raw-input procedure chart through native Core (`procedure-charts-run`).
% Requires NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH; the case is the Core
% procedure-chart fixture that the Rust host also runs.
root = fileparts(fileparts(mfilename('fullpath'))); addpath(root);
cli = getenv('NIRS4ALL_CORE_CLI'); library = getenv('N4M_LIBRARY_PATH');
if isempty(cli) || isempty(library), error('Explicit native runtime paths required'); end
fixture = fullfile(root, 'tests', 'fixtures', 'procedure_charts_v1.json');
if exist(fixture, 'file') ~= 2
    fixture = fullfile(root, '..', 'rust', 'nirs4all', 'tests', 'fixtures', 'procedure_charts_v1', 'cases.json');
end
cases = jsondecode(fileread(fixture)).cases;
if iscell(cases), item = cases{1}; else, item = cases(1); end
dsl = jsondecode(item.dsl_text);
reference = ['"' dsl.steps(1).metadata.controller_id '"'];
recipeText = strrep(item.dsl_text, reference, '"controller:methods.rust.diagnostic-chart"');
directory = tempname(); mkdir(directory); cleanup = onCleanup(@() rmdir(directory, 's'));
recipePath = fullfile(directory, 'recipe.json'); envelopePath = fullfile(directory, 'envelope.json');
file = fopen(recipePath, 'w'); fprintf(file, '%s', recipeText); fclose(file);
file = fopen(envelopePath, 'w'); fprintf(file, '%s', item.envelope_text); fclose(file);
bytes = uint8(hex2dec(reshape(item.x_f64le_hex, 2, []).'));
rows = item.x_shape(1); cols = item.x_shape(2);
X = reshape(typecast(bytes, 'double'), cols, rows).';
ids = reshape(cellstr(item.sample_ids), 1, []);
file = fopen(library, 'r'); libraryBytes = fread(file, Inf, 'uint8=>char').'; fclose(file);
sha = hash('sha256', libraryBytes);

result = nirs4all.runProcedureCharts(recipePath, envelopePath, X, ids, 'cli', cli, ...
    'methodsLibrary', library, 'methodsLibrarySha256', sha);
record = jsondecode(result.record_json);
assert(strcmp(record.procedure_results(1).result_fingerprint, item.expected_result_fingerprint));
assert(~isempty(regexp(result.effective_input, '^[0-9a-f]{64}$', 'once')));
assert(strcmp(result.runtime.library_sha256, sha));
assert(~isfield(result, 'elapsed_ms'));

try
    nirs4all.runProcedureCharts(recipePath, envelopePath, X, ids(1:end-1), 'cli', cli, ...
        'methodsLibrary', library, 'methodsLibrarySha256', sha);
    error('nirs4all:testFailed', 'a sample ID count that differs from the rows must be refused');
catch err
    assert(strcmp(err.identifier, 'nirs4all:ProcedureInput'));
end
