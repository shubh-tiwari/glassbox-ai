/** Binary (IEC) byte units. The UI always shows KiB/MiB/GiB to avoid GB/GiB ambiguity. */
export const KiB = 1024;
export const MiB = 1024 ** 2;
export const GiB = 1024 ** 3;

export function formatBytes(bytes: number, digits = 2): string {
  const abs = Math.abs(bytes);
  if (abs >= GiB) return `${(bytes / GiB).toFixed(digits)} GiB`;
  if (abs >= MiB) return `${(bytes / MiB).toFixed(digits)} MiB`;
  if (abs >= KiB) return `${(bytes / KiB).toFixed(digits)} KiB`;
  return `${bytes} B`;
}
