import {
  nativeWorkspace, nativeWorkspaceCapabilities, type NativeWorkspaceResponse,
  type WorkspaceExperimentEvidence, type WorkspaceSnapshot,
} from '../../src/index.js';

function retainedIndex(snapshot: WorkspaceSnapshot, runId: string): Uint8Array {
  const evidence: WorkspaceExperimentEvidence = snapshot.resolve(runId);
  return evidence.read('experiment.json');
}

const capabilities = await nativeWorkspaceCapabilities();
const identity: NativeWorkspaceResponse = await nativeWorkspace('fruit', { name: 'identity' });
if (capabilities.operations.list?.read_only) {
  const catalog = await nativeWorkspace('fruit', '{"name":"list"}', { expectedRevision: identity.revision });
  const exact: string = catalog.toNativeJSON();
  void exact;
}
