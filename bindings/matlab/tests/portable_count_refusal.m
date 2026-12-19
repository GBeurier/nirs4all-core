% SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
% Public-facade guard check only: no dataset, kernel, controller or numerical fit.
addpath(fullfile(fileparts(mfilename('fullpath')), '..'));

snv = struct('class', 'n4m.SNV');
model = struct('model', struct('class', 'n4m.PLSRegression', ...
    'params', struct('n_components', 1)));
expectedMessage = 'Unsupported portable KennardStone parameter ''n_train'': training-count splits are not supported by this execution profile.';

suppliedCounts = {struct('n_train', 2), struct('n_train', 2, 'test_size', 0.5), ...
    struct('n_train', 0), struct('n_train', false)};
for idx = 1:numel(suppliedCounts)
    ks = struct('class', 'n4m.KennardStone', 'params', suppliedCounts{idx});
    source = struct('pipeline', {{ks, snv, model}});
    refused = false;
    try
        nirs4all.runPortablePipeline(source, struct());
    catch err
        assert(strcmp(err.identifier, 'nirs4all:UnsupportedOperator'));
        assert(strcmp(err.message, expectedMessage));
        refused = true;
    end
    assert(refused, 'A supplied count must refuse before Methods discovery or dataset coercion.');
end

% Valid omissions must pass parsing, but the empty dataset can never reach a fit.
% [] is the local empty/null count representation; explicit fractions are unchanged.
unsetCounts = {struct(), struct('n_train', []), struct('n_train', '', 'test_size', 0.375)};
for splitter = {'n4m.KennardStone', 'n4m:splitters.kennard_stone', 'n4m.SPXY', 'splitters.spxy', 'n4m:splitters.spxy'}
    for idx = 1:numel(unsetCounts)
        design = struct('class', splitter{1}, 'params', unsetCounts{idx});
        source = struct('pipeline', {{design, snv, model}});
        stoppedWithoutFit = false;
        try
            nirs4all.runPortablePipeline(source, struct());
        catch err
            assert(any(strcmp(err.identifier, {'nirs4all:MissingMethods', 'nirs4all:InvalidDataset'})));
            stoppedWithoutFit = true;
        end
        assert(stoppedWithoutFit, 'Omission control must stop at missing Methods or the empty dataset.');
    end
end

% Preserve explicit wire values through the owner decoder.
wire = jsonencode(struct('pipeline', {{struct('class', 'n4m.KennardStone', ...
    'params', struct('n_train', [])), model}}));
yaml = ['pipeline:' newline '  - class: n4m.KennardStone' newline ...
    '    params:' newline '      n_train: []' newline ...
    '  - model:' newline '      class: n4m.PLSRegression' newline];
flow = '{pipeline: [{class: n4m.KennardStone, params: {n_train: []}}, {model: {class: n4m.PLSRegression}}]}';
for source = {wire, yaml, flow, nirs4all.loadPipelineDefinition(yaml)}
    try
        nirs4all.runPortablePipeline(source{1}, struct());
        error('nirs4all:testFailed', 'Unexpected acceptance of an undeclared count.');
    catch err
        assert(strcmp(err.identifier, 'nirs4all:UnsupportedOperator'), err.message);
        assert(strcmp(err.message, expectedMessage), err.message);
    end
end

% A repeated key must not hide an invalid split from the owner.
duplicateYaml = strrep(yaml, 'n_train: []', ['test_size: 0' newline '      test_size: 0.25']);
duplicateJson = strrep(wire, '"n_train":[]', '"test_size":0,"test_size":0.25');
for source = {duplicateYaml, duplicateJson}
    try
        nirs4all.runPortablePipeline(source{1}, struct());
        error('nirs4all:testFailed', 'Duplicate split parameter was lost.');
    catch err
        assert(strcmp(err.identifier, 'nirs4all:InvalidPipeline'), err.message);
        assert(~isempty(strfind(err.message, 'duplicate')), err.message);
    end
end
try
    nirs4all.runPortablePipeline('{"pipeline":[', struct());
    error('nirs4all:testFailed', 'Invalid JSON accepted.');
catch err
    assert(strcmp(err.identifier, 'nirs4all:InvalidPipeline'), err.message);
end

snv.params = struct('n_train', []);
try
    nirs4all.runPortablePipeline(struct('steps', {{snv, model}}), struct());
    error('nirs4all:testFailed', 'Unexpected acceptance of an SNV count.');
catch err
    assert(strcmp(err.identifier, 'nirs4all:UnsupportedOperator'), err.message);
    assert(~isempty(strfind(err.message, '.params.n_train')), err.message);
    assert(isempty(strfind(err.message, 'KennardStone')), err.message);
end

fprintf('portable_count_refusal: supplied counts refused and omissions accepted through parsing; no fits.\n');
