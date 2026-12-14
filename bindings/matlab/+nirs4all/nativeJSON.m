function text = nativeJSON(value)
%NATIVEJSON Preserve binary64, integer tokens and singleton cell arrays.
% Use cells for explicit arrays (including one-element arrays), a cell of
% rows for a one-column matrix, and structs for JSON objects.
if isstruct(value) && isscalar(value)
    keys = fieldnames(value);
    fields = cell(size(keys));
    for i = 1:numel(keys)
        fields{i} = [jsonencode(keys{i}) ':' nirs4all.nativeJSON(value.(keys{i}))];
    end
    text = ['{' strjoin(fields, ',') '}'];
elseif iscell(value) || isstruct(value)
    if isstruct(value), value = num2cell(value); end
    parts = cellfun(@nirs4all.nativeJSON, value(:).', 'UniformOutput', false);
    text = ['[' strjoin(parts, ',') ']'];
elseif isnumeric(value) && ~isempty(value)
    if ~isreal(value) || ~ismatrix(value) || any(~isfinite(value(:)))
        error('nirs4all:NativeJSON', 'Expected finite real numbers');
    end
    if ~isvector(value)
        rows = mat2cell(value, ones(size(value,1),1), size(value,2));
        text = nirs4all.nativeJSON(rows);
    else
        if isa(value, 'uint64'), fmt = '%u,';
        elseif isinteger(value), fmt = '%d,';
        else, fmt = '%.17g,'; end
        text = sprintf(fmt, value);
        text(end) = [];
        if ~isscalar(value), text = ['[' text ']']; end
    end
else
    text = jsonencode(value);
end
end
