function [receipt, nativeJson] = preparePythonRuntime(lock, destination, python, uv, wheelhouse, varargin)
%PREPAREPYTHONRUNTIME Prepare trusted local wheels in an existing POSIX cache.
% Use fileread for the Python lock to retain hyphenated keys and singleton
% arrays. Core runs import probes. Keep nativeJson for lossless exchange.
% For recovery pass 'restoreInventorySha256', receipt.inventory.lock_sha256.
p = inputParser;
addParameter(p, 'cli', '');
addParameter(p, 'restoreInventorySha256', '');
parse(p, varargin{:});
flags = struct('destination', char(destination), 'python', char(python), ...
    'uv', char(uv), 'wheelhouse', char(wheelhouse));
if ~any(strcmp(p.UsingDefaults, 'restoreInventorySha256'))
    flags.restore_inventory_sha256 = p.Results.restoreInventorySha256;
end
if isstring(lock), lock = char(lock); end
[receipt, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'runtime-prepare-python', lock, flags);
end
