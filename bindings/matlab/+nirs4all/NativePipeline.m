classdef NativePipeline
    %NATIVEPIPELINE Native DAG CV/OOF/refit over a live Methods catalog recipe.
    % JSON Package V2 transport; this product envelope is distinct from .n4a.
    properties (SetAccess=private)
        nativeJson
        config
        outcome
        coreCli
        methodsLibrary
    end
    methods (Access=private)
        function self = NativePipeline(nativeJson, cli, library)
            record = jsondecode(nativeJson);
            self.nativeJson = nativeJson; self.config = record.config;
            self.outcome = record.training_outcome; self.coreCli = cli; self.methodsLibrary = library;
        end
    end
    methods (Static)
        function self = fit(recipe, dataset, varargin)
            p = inputParser;
            addParameter(p, 'operands', []);
            addParameter(p, 'predictionNames', {});
            addParameter(p, 'sourceId', 'spectra'); addParameter(p, 'cli', '');
            addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            if isa(dataset, 'nirs4all.PublicDataset'), dataset = dataset.toJSON();
            elseif ~ischar(dataset), dataset = nirs4all.nativeJSON(dataset); end
            record = ['{"dataset":' dataset];
            if (isstruct(recipe) && isfield(recipe, 'bases')) || ...
                    (ischar(recipe) && isfield(jsondecode(recipe), 'bases'))
                record = [record ',"stack":' nirs4all.nativeObjectJSON(recipe)];
            else
                record = [record ',"pipeline":' nirs4all.nativeRecipeJSON(recipe)];
            end
            if ~isempty(options.operands)
                record = [record ',"operands":' nirs4all.nativeObjectJSON(options.operands)];
            end
            if ~isempty(options.predictionNames)
                record = [record ',"prediction_names":' jsonencode(options.predictionNames)];
            end
            record = [record '}'];
            [~, id] = fileparts(tempname());
            flags = struct('source_id', options.sourceId, 'methods_library', options.methodsLibrary, 'run_id', ['run:matlab:pipeline:' id]);
            [result, nativeJson, cli] = nirs4all.workflowCli(options.cli, 'pipeline-run', record, flags);
            if isfield(result, 'blocks')
                self = result;
                self.nativeJson = nativeJson;
            else
                self = nirs4all.NativePipeline(nativeJson, cli, options.methodsLibrary);
            end
        end
        function self = load(path, varargin)
            p = inputParser; addParameter(p, 'cli', '');
            addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH')); parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            [~, nativeJson, cli] = nirs4all.workflowCli(p.Results.cli, 'pipeline-load', fileread(path), struct());
            self = nirs4all.NativePipeline(nativeJson, cli, options.methodsLibrary);
        end
    end
    methods
        function [result, nativeJson] = predict(self, X, varargin)
            p = inputParser; addParameter(p, 'sampleIds', {});
            addParameter(p, 'methodsLibrary', self.methodsLibrary);
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIBRARY_PATH'); end
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            if isempty(options.sampleIds), options.sampleIds = arrayfun(@(i) sprintf('predict:%d', i), 1:size(X,1), 'UniformOutput', false); end
            rows = mat2cell(X, ones(size(X,1),1), size(X,2));
            if size(X,2) == 1, rows = num2cell(rows); end
            record = ['{"model":' self.nativeJson ',"x":' nirs4all.nativeJSON(rows) ',"sample_ids":' jsonencode(options.sampleIds) '}'];
            [~, id] = fileparts(tempname());
            [result, nativeJson] = nirs4all.workflowCli(self.coreCli, 'pipeline-predict', record, struct('methods_library', options.methodsLibrary, 'run_id', ['run:matlab:predict:' id]));
        end
        function path = export(self, path)
            nirs4all.workflowCli(self.coreCli, 'pipeline-export', self.nativeJson, struct('destination', path));
        end
        function bytes = exportAffine(self)
            %EXPORTAFFINE Export eligible scalar stacks as native N4MM bytes.
            result = nirs4all.workflowCli(self.coreCli, 'stack-export-affine', self.nativeJson, ...
                struct('methods_library', self.methodsLibrary));
            bytes = uint8(result.n4mm);
        end
        function model = retrain(self, dataset, varargin)
            p = inputParser;
            addParameter(p, 'operands', []);
            addParameter(p, 'methodsLibrary', self.methodsLibrary);
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIBRARY_PATH'); end
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            if isa(dataset, 'nirs4all.PublicDataset'), dataset = dataset.toJSON();
            elseif ~ischar(dataset), dataset = nirs4all.nativeJSON(dataset); end
            record = ['{"model":' self.nativeJson ',"dataset":' dataset];
            if ~isempty(options.operands)
                record = [record ',"operands":' nirs4all.nativeObjectJSON(options.operands)];
            end
            record = [record '}'];
            [~, id] = fileparts(tempname());
            [~, nativeJson, cli] = nirs4all.workflowCli(self.coreCli, 'pipeline-retrain', record, ...
                struct('methods_library', options.methodsLibrary, 'run_id', ['run:matlab:retrain:' id]));
            model = nirs4all.NativePipeline(nativeJson, cli, options.methodsLibrary);
        end
    end
end
