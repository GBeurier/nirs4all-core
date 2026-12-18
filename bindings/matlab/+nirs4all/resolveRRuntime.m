function [lock, nativeJson] = resolveRRuntime(requirements, bundle, varargin)
%RESOLVERRUNTIME Resolve the versions in a trusted Linux R distribution.
% Core runs the supplied Rscript after verifying a private copy. Pass
% nirs4all.r-requirements.v1 as JSON text to preserve exact package names.
% Review nativeJson before supplying it to prepareRRuntime.
p = inputParser;
addParameter(p, 'cli', '');
parse(p, varargin{:});
flags = struct('bundle', char(bundle));
if isstring(requirements), requirements = char(requirements); end
[lock, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'runtime-resolve-r', requirements, flags);
end
