function text = nativeObjectJSON(value)
%NATIVEOBJECTJSON Accept an exact owner JSON object or a host structure.
if ischar(value)
    text = value;
else
    text = nirs4all.nativeJSON(value);
end
end
