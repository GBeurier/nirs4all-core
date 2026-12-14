import {
  loadBrowserPipeline,
  runBrowserPipeline,
  predictBrowserPipeline,
  type BrowserNativeDatasetRecord,
  type BrowserNativePipelineOptions,
} from '../../src/index.js';

export async function consumeBrowserTransport(
  record: BrowserNativeDatasetRecord,
  options: BrowserNativePipelineOptions,
) {
  const metadataRecord: BrowserNativeDatasetRecord = {
    ...record,
    dataset: {
      ...record.dataset,
      target_names: ['class_a', 'class_b'],
      task_type: 'classification',
      source_alignment: 'left',
      target_mask: { dtype: 'bool', shape: [0, 2], values: [] },
      independent_unit_ids: [],
      repetition_ids: [],
    },
  };
  const fitted = await runBrowserPipeline(record, options);
  if ("blocks" in fitted) return fitted.blocks;
  const loaded = await loadBrowserPipeline(fitted.export(), options);
  await loaded.predict(record);
  await loaded.retrain(record);
  await loaded.predict(metadataRecord);
  return predictBrowserPipeline(loaded, record);
}

// @ts-expect-error Transport requires the public dataset envelope and identities.
void runBrowserPipeline({ dataset: {} }, { pipeline: { steps: [], candidates: [] } });

import { loadArchiveV2Native } from 'nirs4all';
import type { EstimatorControllerOptions } from 'nirs4all/methods/n4m-estimator-controller';
import type { ProcedureChartOptions } from 'nirs4all/methods/n4m-procedure-chart';

export async function methodsBridge(): Promise<
  EstimatorControllerOptions['coreNative'] & ProcedureChartOptions['coreNative']
> {
  return loadArchiveV2Native();
}

import {
  runBrowserNumericalProcedure,
  runProcedureCharts,
  runStagedSelectionPipeline,
  type BrowserStackRecipe,
  type ProcedureMatrix,
} from 'nirs4all';

export async function consumeMethodsOperations(
  record: BrowserNativeDatasetRecord,
  stack: BrowserStackRecipe,
  source: ProcedureMatrix,
  operation: Record<string, unknown>,
  methodsWasmSha256: string,
) {
  const stacked = await runStagedSelectionPipeline(record, { stack });
  const result = await runBrowserPipeline(record, {
    pipeline: { steps: [{ method_id: 'filters.y_outlier', role: 'sample_filter' }], candidates: [{}] },
  });
  const chart = await runProcedureCharts({ operation }, source, { methodsWasmSha256 });
  const analysis = await runBrowserNumericalProcedure({ source, operation, sample_ids: source.sample_ids });
  return [stacked.export(), 'blocks' in result && result.blocks, chart.recordJson, analysis.outputs];
}
