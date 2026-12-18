function [lock, nativeJson] = resolvePythonRuntime(requirements, python, uv, wheelhouse, varargin)
%RESOLVEPYTHONRUNTIME Resolve an offline POSIX wheel lock for review.
% Pass nirs4all.python-requirements.v1 as JSON text to preserve package
% names. Core uses the approved Python and uv without importing the wheels.
% After approval pass nativeJson to preparePythonRuntime for exact keys.
p = inputParser;
addParameter(p, 'cli', '');
parse(p, varargin{:});
flags = struct('python', char(python), 'uv', char(uv), 'wheelhouse', char(wheelhouse));
if isstring(requirements), requirements = char(requirements); end
[lock, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'runtime-resolve-python', requirements, flags);
end
