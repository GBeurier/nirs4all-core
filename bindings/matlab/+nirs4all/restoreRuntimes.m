function [reply, nativeJson] = restoreRuntimes(workspace, request, destination, varargin)
%RESTORERUNTIMES Restore managed installations with explicit host approval.
% Supply a trusted nirs4all.runtime-restore.v1 request as JSON text and a
% private cache directory. This operation can execute local Python or R.
p = inputParser;
addParameter(p, 'cli', '');
parse(p, varargin{:});
flags = struct('workspace', char(workspace), 'destination', char(destination));
if isstring(request), request = char(request); end
[reply, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'runtime-restore', request, flags);
end
