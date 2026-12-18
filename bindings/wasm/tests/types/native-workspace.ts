import { nativeWorkspace, nativeWorkspaceCapabilities, type NativeWorkspaceResponse } from '../../src/index.js';

const capabilities = await nativeWorkspaceCapabilities();
const identity: NativeWorkspaceResponse = await nativeWorkspace('fruit', { name: 'identity' });
if (capabilities.operations.list?.read_only) {
  const catalog = await nativeWorkspace('fruit', '{"name":"list"}', { expectedRevision: identity.revision });
  const exact: string = catalog.toNativeJSON();
  void exact;
}
