// Prefix an absolute site path with the configured base ("/" or "/<repo>").
const base = import.meta.env.BASE_URL.replace(/\/$/, "");
export const url = (path: string) => `${base}${path.startsWith("/") ? path : `/${path}`}`;
