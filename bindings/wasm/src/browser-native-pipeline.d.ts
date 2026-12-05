/** JSON transport shape; native IO validates the complete dataset contract. */
export interface BrowserNativeDatasetRecord {
  schema: 'nirs4all.dataset.v1' | 'nirs4all.dataset.v2';
  schema_version: 1 | 2;
  dataset: {
    schema: 'nirs4all.multimodal-dataset';
    schema_version: 1;
    name: string;
    sample_ids: string[];
    sources: object[];
    y: object | null;
    groups: object | null;
    partitions: object;
    target_names?: string[];
    task_type?: 'regression' | 'classification' | null;
    source_alignment?: 'strict' | 'left';
    target_mask?: object | null;
    independent_unit_ids?: string[];
    repetition_ids?: string[];
  };
  origin_ids: string[];
  fold_ids: (string | null)[];
}
export interface BrowserNativeStep { method_id: string; role: 'transformer' | 'selector' | 'regressor' | 'classifier'; params?: Record<string, unknown>; }
export interface BrowserNativeRecipe { steps: BrowserNativeStep[]; candidates: Record<string, unknown>[]; }
/** A manifest-declared Methods splitter (role `splitter`); its folds become the DAG-ML FoldSet. */
export interface N4mSplitterDeclaration { method_id: string; params?: Record<string, unknown>; }
/** `splitter` replaces the default K-fold and is refused with declared fold IDs or `folds`. */
export interface BrowserNativePipelineOptions { pipeline: BrowserNativeRecipe; splitter?: N4mSplitterDeclaration; sourceId?: string; seed?: number; folds?: number; runId?: string; dagMl?: unknown; methods?: unknown; io?: unknown; estimatorAdapter?: unknown; }
export declare class BrowserNativePipeline {
  readonly config: { source_id: string; pipeline: BrowserNativeRecipe };
  readonly outcome: Record<string, unknown>;
  /** Signed splitter declaration (with the Methods ABI that ran it), or null for K-fold/declared folds. */
  readonly splitter: (Required<N4mSplitterDeclaration> & { methods_abi: string }) | null;
  export(): string;
  predict(value: BrowserNativeDatasetRecord, options?: Partial<BrowserNativePipelineOptions>): Promise<Record<string, unknown>>;
  retrain(value: BrowserNativeDatasetRecord, options?: Partial<BrowserNativePipelineOptions>): Promise<BrowserNativePipeline>;
  compare(query?: Record<string, unknown>): unknown;
}
export declare function runBrowserPipeline(value: BrowserNativeDatasetRecord, options: BrowserNativePipelineOptions): Promise<BrowserNativePipeline>;
export declare function loadBrowserPipeline(text: string, options?: Partial<BrowserNativePipelineOptions>): Promise<BrowserNativePipeline>;
export declare function predictBrowserPipeline(model: BrowserNativePipeline, value: BrowserNativeDatasetRecord, options?: Partial<BrowserNativePipelineOptions>): Promise<Record<string, unknown>>;
/**
 * Options of the explicit one-shot holdout: a one-fold Methods `splitter`, a native recipe ending in a
 * regressor and exactly ONE fixed candidate. `pipelineStepsAdapter` overrides `dag-ml-wasm/n4m-controller`.
 */
export interface BrowserHoldoutOptions extends BrowserNativePipelineOptions { splitter: N4mSplitterDeclaration; pipelineStepsAdapter?: unknown; }
/** DAG-ML `single_resampled_holdout_bank.v1` evaluation plus its train-only initial REFIT package. */
export declare class BrowserHoldoutResult {
  private constructor();
  /** Exact DAG-ML `InitialFullRefitPackage` JSON text, fitted on the split's train rows only. */
  readonly packageJson: string;
  /**
   * DAG-ML bank result: one variant with test-fold predictions, targets and RMSE evidence; `selected` cohorts.
   * One target: `variants[0].report`. Several targets: `report` is null and `target_reports` holds one scalar
   * report per target, in `config.target_names` order (DAG-ML per-target profile).
   */
  readonly bank: Record<string, unknown>;
  /** The Methods FoldSet that DAG-ML evaluated (one `resampled` fold). */
  readonly foldSet: import('./n4m-fold-set.js').N4mFoldSet;
  readonly splitter: Required<N4mSplitterDeclaration> & { methods_abi: string };
  /** `target_names` is the forwarded IO target order; `report_profile` the DAG-ML profile declared for it. */
  readonly config: { source_id: string; pipeline: BrowserNativeRecipe; seed: number; target_names: string[];
    report_profile: 'regression_report.population_rmse_ratios.v1' | 'regression_report.population_rmse_ratios.per_target.v1' };
  /** Replay the train-only package on target-free predict rows (PREDICT, no FIT). */
  predict(value: BrowserNativeDatasetRecord, options?: Partial<BrowserHoldoutOptions>): Promise<Record<string, unknown>>;
}
/** Explicit one-shot holdout of one fixed candidate; never ranks candidates and never falls back. */
export declare function runBrowserHoldout(value: BrowserNativeDatasetRecord, options: BrowserHoldoutOptions): Promise<BrowserHoldoutResult>;
export declare function predictBrowserHoldout(packageJson: string, value: BrowserNativeDatasetRecord, options?: Partial<BrowserHoldoutOptions>): Promise<Record<string, unknown>>;
