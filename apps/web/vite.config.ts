import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

/** Lets the notebook's Stop button interrupt Python without losing its variables: browsers allow shared memory only with these. */
const headers = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };

export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "./",
  server: { headers },
  preview: { headers },
  worker: { format: "es" },
});
