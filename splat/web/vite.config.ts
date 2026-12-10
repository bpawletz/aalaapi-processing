import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 3100,
    host: true,
  },
  build: {
    target: "esnext",
    outDir: "dist",
  },
});
