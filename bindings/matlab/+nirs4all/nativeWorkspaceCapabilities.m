function [response, nativeJson] = nativeWorkspaceCapabilities(varargin)
%NATIVEWORKSPACECAPABILITIES Describe workspace operations without opening a project.
% read_only preserves the catalog. An export can still write external files.
p = inputParser;
addParameter(p, 'cli', '');
parse(p, varargin{:});
[response, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'workspace-capabilities', [], struct());
end
