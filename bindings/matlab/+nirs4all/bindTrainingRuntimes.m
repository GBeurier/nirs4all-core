function [reply, nativeJson] = bindTrainingRuntimes(trainingRequest, request, varargin)
%BINDTRAININGRUNTIMES Match local installations to every signed DAG training node.
% Pass the original training request file and nirs4all.runtime-bind-training.v1
% JSON text. Returned installation indices are zero-based. No workers start.
p = inputParser;
addParameter(p, 'cli', '');
parse(p, varargin{:});
flags = struct('training_request', char(trainingRequest));
if isstring(request), request = char(request); end
[reply, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'runtime-bind-training', request, flags);
end
