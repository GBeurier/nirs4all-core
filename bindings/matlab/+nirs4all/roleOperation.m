function [result, nativeJson] = roleOperation(operation, request, varargin)
%ROLEOPERATION Fit one authorized training view or apply a cold V8 model.
p = inputParser();
addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
addParameter(p, 'cli', '');
parse(p, varargin{:});
if ~any(strcmp(operation, {'fit','apply'}))
    error('nirs4all:RoleOperation', 'Expected fit or apply');
end
[result, nativeJson] = nirs4all.workflowCli(p.Results.cli, ['role-' operation], ...
    nirs4all.nativeObjectJSON(request), struct('methods_library', p.Results.methodsLibrary));
end
