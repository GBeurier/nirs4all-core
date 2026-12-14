function [result, nativeJson] = runProcedureCharts(recipePath, envelopePath, X, sampleIds, varargin)
%RUNPROCEDURECHARTS Run a raw-input Methods chart recipe through native Core.
%   RESULT = nirs4all.runProcedureCharts(RECIPE, ENVELOPE, X, IDS) passes both
%   JSON files unchanged. X is a real double matrix, including non-finite
%   values. IDS is a cell array of sample IDs in row order. Core executes the
%   supplied recipe and returns the owner record and package as exact JSON.
%   [RESULT, NATIVEJSON] also returns the exact transport response.
%   For a single operation pass [] for both paths and supply 'operation'
%   with named targets, domains and optional scoped draws. For a chart DSL
%   pass 'bindings' with targets, paired, references, independent_operators
%   and procedure_references as needed. Use a struct for bindings. Operations also accept exact JSON.
%   Options are 'axis', 'packageId', 'methodsLibrary', 'methodsLibrarySha256'
%   and 'cli'. The library and its digest default to N4M_LIBRARY_PATH and
%   N4M_EXPECTED_LIBRARY_SHA256. CLI defaults to NIRS4ALL_CORE_CLI.
p = inputParser();
addParameter(p, 'operation', []);
addParameter(p, 'bindings', struct());
addParameter(p, 'axis', []);
addParameter(p, 'packageId', nirs4all.temporaryRunId('package:matlab:procedure:'));
addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
addParameter(p, 'methodsLibrarySha256', getenv('N4M_EXPECTED_LIBRARY_SHA256'));
addParameter(p, 'cli', '');
parse(p, varargin{:}); options = p.Results;
if ~isa(X, 'double') || ~isreal(X) || issparse(X) || ~ismatrix(X) || ...
        ~iscellstr(sampleIds) || numel(sampleIds) ~= size(X, 1)
    error('nirs4all:ProcedureInput', 'Expected a real double matrix and one sample ID per row');
end
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
matrix = fullfile(directory, 'matrix.f64le');
file = fopen(matrix, 'wb', 'ieee-le');
if file < 0, error('nirs4all:ProcedureInput', 'Cannot stage the chart matrix'); end
count = fwrite(file, X.', 'double');
closed = fclose(file);
if count ~= numel(X) || closed ~= 0
    error('nirs4all:ProcedureInput', 'Cannot write the complete chart matrix');
end
record = struct('sample_ids', {reshape(sampleIds, 1, [])}, ...
    'cols', size(X, 2), 'package_id', options.packageId);
if ~isempty(options.axis), record.axis = num2cell(options.axis(:).'); end
flags = struct('matrix', matrix, ...
    'methods_library', nirs4all.n4aAbsolutePath(options.methodsLibrary), ...
    'methods_library_sha256', options.methodsLibrarySha256);
if isempty(options.operation)
    flags.recipe = nirs4all.n4aAbsolutePath(recipePath);
    flags.training_envelope = nirs4all.n4aAbsolutePath(envelopePath);
    keys = fieldnames(options.bindings);
    for i = 1:numel(keys)
        if ~ismember(keys{i}, {'targets','paired','references','independent_operators','procedure_references'})
            error('nirs4all:ProcedureInput', 'Unknown chart binding');
        end
        record.(keys{i}) = options.bindings.(keys{i});
    end
    record = nirs4all.nativeJSON(record);
else
    if ~isempty(recipePath) || ~isempty(envelopePath) || ~isempty(fieldnames(options.bindings))
        error('nirs4all:ProcedureInput', 'An operation and chart recipe are mutually exclusive');
    end
    record = nirs4all.nativeJSON(record);
    record = [record(1:end-1) ',"operation":' nirs4all.nativeObjectJSON(options.operation) '}'];
end
[result, nativeJson] = nirs4all.workflowCli(options.cli, 'procedure-charts-run', record, flags);
end
