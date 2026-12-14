function [result, nativeJson] = runNumericalProcedure(request, varargin)
%RUNNUMERICALPROCEDURE Execute a structured analysis over keyed source rows.
% Supply source, sample_ids and operation as a struct or exact JSON.
p = inputParser();
addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
addParameter(p, 'cli', '');
parse(p, varargin{:});
flags = struct('methods_library', p.Results.methodsLibrary);
[result, nativeJson] = nirs4all.workflowCli(p.Results.cli, ...
    'numerical-procedure-run', nirs4all.nativeObjectJSON(request), flags);
end
