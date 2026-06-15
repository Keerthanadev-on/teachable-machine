// Stub storage - samples stored in-browser as data URLs, no server upload needed
export async function storagePut(
  _key: string,
  blob: Blob,
  _type: string
): Promise<{ url: string; key: string }> {
  const url = URL.createObjectURL(blob);
  return { url, key: _key };
}
