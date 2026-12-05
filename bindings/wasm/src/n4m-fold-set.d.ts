import type { N4mSplitterDeclaration } from './browser-native-pipeline.js';
export type { N4mSplitterDeclaration } from './browser-native-pipeline.js';
/** DAG-ML FoldSet JSON: native train/validation order, labels kept in `sample_groups`. */
export interface N4mFoldSet {
  id: string;
  sample_ids: string[];
  folds: { fold_id: string; train_sample_ids: string[]; validation_sample_ids: string[]; metadata: Record<string, unknown> }[];
  sample_groups: Record<string, string>;
  /** Present when samples are not validated exactly once (for example a single train/test split). */
  partition_mode?: 'resampled';
}
export interface N4mSplitterInputs {
  sampleIds: string[];
  /** Row-major features, one row per sample. */
  X: number[][];
  /** Row-major targets; several columns reach Methods unchanged. Passed only when the manifest declares `y`. */
  Y?: number[][] | null;
  /** One label per sample; passed (as first-seen integer codes) only when the manifest declares `groups`. */
  groups?: (string | number)[] | null;
  /** Labels DAG-ML uses for its group-boundary check (defaults to none). */
  sampleGroups?: Record<string, string> | null;
  id?: string;
}
export declare function n4mSplitterSpec(splitter: N4mSplitterDeclaration): Required<N4mSplitterDeclaration>;
export declare function n4mSplitterFoldSet(methods: unknown, splitter: N4mSplitterDeclaration, inputs: N4mSplitterInputs):
  { foldSet: N4mFoldSet; splitter: Required<N4mSplitterDeclaration> & { methods_abi: string } };
