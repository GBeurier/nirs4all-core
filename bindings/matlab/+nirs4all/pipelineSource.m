function [source, extension] = pipelineSource(source)
%PIPELINESOURCE Snapshot a document once for local display or owner execution.
extension = '';
if isstring(source), source = char(source); end
if ~ischar(source), return; end
path = pathLikeSource(source);
if isempty(path), return; end
if exist(path, 'file') ~= 2
    error('nirs4all:MissingPipelineFile', 'Configuration file does not exist: %s', path);
end
source = fileread(path);
[~, ~, extension] = fileparts(path);
extension = lower(extension);
end

function path = pathLikeSource(source)
path = '';
if ~isempty(regexp(source, '[\r\n]', 'once'))
    return
end
[~, ~, extension] = fileparts(source);
if any(strcmpi(extension, {'.json', '.yaml', '.yml'})) || exist(source, 'file') == 2
    path = source;
end
end
