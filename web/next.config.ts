import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants";

// Production: a static export that FastAPI serves from the same origin, so one small container runs everything.
// Development: `next dev` proxies /api to the Python server.
export default function config(phase: string): NextConfig {
  if (phase === PHASE_DEVELOPMENT_SERVER) {
    const api = process.env.API_URL ?? "http://127.0.0.1:8000";
    return { rewrites: async () => [{ source: "/api/:path*", destination: `${api}/api/:path*` }] };
  }
  return { output: "export", trailingSlash: true };
}
