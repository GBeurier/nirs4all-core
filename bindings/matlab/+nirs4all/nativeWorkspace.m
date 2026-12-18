function [response, nativeJson] = nativeWorkspace(path, operation, fields, varargin)
%NATIVEWORKSPACE Access a local Core project with no Python runtime.
% The second output preserves original JSON shapes and integer fingerprints.
% Set fields.expected_revision to require a specific catalog revision.
if nargin < 3, fields = struct(); end
p = inputParser;
addParameter(p, 'cli', '');
addParameter(p, 'readOnly', false, @(x) islogical(x) && isscalar(x));
addParameter(p, 'methodsLibrary', '');
parse(p, varargin{:});
if ~isstruct(fields) || ~isscalar(fields) || isfield(fields, 'name')
    error('nirs4all:WorkspaceRequest', 'Expected operation fields without name');
end
fields.name = char(operation);
request = struct('schema', 'nirs4all.native-workspace.v1', ...
    'read_only', p.Results.readOnly, 'operation', fields);
if isfield(fields, 'expected_revision')
    request.expected_revision = fields.expected_revision;
    request.operation = rmfield(fields, 'expected_revision');
end
flags = struct('workspace', char(path));
if ~isempty(p.Results.methodsLibrary), flags.methods_library = p.Results.methodsLibrary; end
[response, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'workspace', request, flags);
end
