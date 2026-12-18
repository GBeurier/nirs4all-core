function [receipt, nativeJson] = prepareRRuntime(lock, destination, bundle, varargin)
%PREPARERRUNTIME Prepare a trusted private R bundle in an existing Linux cache.
% Pass the lock as JSON text to preserve exact package names. Core checks
% the distribution before loading namespaces. Keep nativeJson for exchange.
% For recovery pass 'restoreInventorySha256', receipt.inventory.lock_sha256.
p = inputParser;
addParameter(p, 'cli', '');
addParameter(p, 'restoreInventorySha256', '');
parse(p, varargin{:});
flags = struct('destination', char(destination), 'bundle', char(bundle));
if ~any(strcmp(p.UsingDefaults, 'restoreInventorySha256'))
    flags.restore_inventory_sha256 = p.Results.restoreInventorySha256;
end
if isstring(lock), lock = char(lock); end
[receipt, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'runtime-prepare-r', lock, flags);
end
